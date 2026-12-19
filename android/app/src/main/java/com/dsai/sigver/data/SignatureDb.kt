package com.dsai.sigver.data

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

data class Client(val id: Long, val name: String, val externalId: String, val created: Long)

/** One Verify / Identify check, for the activity list. Only the outcome is kept, never the image. */
data class Event(val id: Long, val time: Long, val kind: String, val clientId: Long?, val clientName: String, val accepted: Boolean, val score: Float)

/** One stored reference vector. Original captures also keep their (encrypted) ink crop for re-embedding. */
data class RefRow(val id: Long, val clientId: Long, val augmented: Boolean, val modelVersion: String, val emb: FloatArray, val inkPng: ByteArray?)

class SignatureDb(ctx: Context) : SQLiteOpenHelper(ctx, "signatures.db", null, 2) {

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL("CREATE TABLE clients(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, ext_id TEXT NOT NULL, created INTEGER NOT NULL)")
        db.execSQL(
            "CREATE TABLE refs(id INTEGER PRIMARY KEY AUTOINCREMENT, client_id INTEGER NOT NULL REFERENCES clients(id) ON DELETE CASCADE, " +
                "augmented INTEGER NOT NULL, model_version TEXT NOT NULL, emb BLOB NOT NULL, ink BLOB)"
        )
        db.execSQL("CREATE INDEX refs_client ON refs(client_id)")
        createEvents(db)
    }

    private fun createEvents(db: SQLiteDatabase) {
        db.execSQL(
            "CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, time INTEGER NOT NULL, kind TEXT NOT NULL, " +
                "client_id INTEGER, client_name TEXT NOT NULL, accepted INTEGER NOT NULL, score REAL NOT NULL)"
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        if (oldVersion < 2) createEvents(db)
    }

    fun addEvent(kind: String, clientId: Long?, clientName: String, accepted: Boolean, score: Float) {
        writableDatabase.insert("events", null, ContentValues().apply {
            put("time", System.currentTimeMillis()); put("kind", kind)
            if (clientId != null) put("client_id", clientId)
            put("client_name", clientName); put("accepted", if (accepted) 1 else 0); put("score", score)
        })
        writableDatabase.execSQL("DELETE FROM events WHERE id NOT IN (SELECT id FROM events ORDER BY id DESC LIMIT 200)")
    }

    fun events(limit: Int = 50): List<Event> =
        readableDatabase.rawQuery("SELECT id,time,kind,client_id,client_name,accepted,score FROM events ORDER BY id DESC LIMIT $limit", null).use { c ->
            buildList {
                while (c.moveToNext()) add(Event(c.getLong(0), c.getLong(1), c.getString(2), if (c.isNull(3)) null else c.getLong(3),
                    c.getString(4), c.getInt(5) == 1, c.getFloat(6)))
            }
        }

    fun clearEvents() { writableDatabase.delete("events", null, null) }

    override fun onConfigure(db: SQLiteDatabase) {
        db.setForeignKeyConstraintsEnabled(true)
    }

    fun addClient(name: String, extId: String, refs: List<Triple<Boolean, FloatArray, ByteArray?>>, modelVersion: String): Long {
        val db = writableDatabase
        db.beginTransaction()
        try {
            val id = db.insertOrThrow("clients", null, ContentValues().apply {
                put("name", name); put("ext_id", extId); put("created", System.currentTimeMillis())
            })
            for ((aug, emb, ink) in refs) insertRef(db, id, aug, emb, ink, modelVersion)
            db.setTransactionSuccessful()
            return id
        } finally {
            db.endTransaction()
        }
    }

    private fun insertRef(db: SQLiteDatabase, clientId: Long, aug: Boolean, emb: FloatArray, ink: ByteArray?, ver: String) {
        db.insertOrThrow("refs", null, ContentValues().apply {
            put("client_id", clientId); put("augmented", if (aug) 1 else 0); put("model_version", ver)
            put("emb", SecureBox.encrypt(SecureBox.floatsToBytes(emb)))
            if (ink != null) put("ink", SecureBox.encrypt(ink))
        })
    }

    /** Replace all vectors of a client (used after a model update). */
    fun replaceRefs(clientId: Long, refs: List<Triple<Boolean, FloatArray, ByteArray?>>, ver: String) {
        val db = writableDatabase
        db.beginTransaction()
        try {
            db.delete("refs", "client_id=?", arrayOf(clientId.toString()))
            for ((aug, emb, ink) in refs) insertRef(db, clientId, aug, emb, ink, ver)
            db.setTransactionSuccessful()
        } finally {
            db.endTransaction()
        }
    }

    fun deleteClient(id: Long) {
        writableDatabase.delete("clients", "id=?", arrayOf(id.toString()))
        writableDatabase.execSQL("UPDATE events SET client_id=NULL WHERE client_id=?", arrayOf(id))
    }

    fun clients(): List<Client> = readableDatabase.rawQuery("SELECT id,name,ext_id,created FROM clients ORDER BY name", null).use { c ->
        buildList { while (c.moveToNext()) add(Client(c.getLong(0), c.getString(1), c.getString(2), c.getLong(3))) }
    }

    fun refs(withInk: Boolean = false): List<RefRow> {
        val cols = if (withInk) "id,client_id,augmented,model_version,emb,ink" else "id,client_id,augmented,model_version,emb,NULL"
        return readableDatabase.rawQuery("SELECT $cols FROM refs", null).use { c ->
            buildList {
                while (c.moveToNext()) {
                    val ink = if (c.isNull(5)) null else SecureBox.decrypt(c.getBlob(5))
                    add(RefRow(c.getLong(0), c.getLong(1), c.getInt(2) == 1, c.getString(3), SecureBox.bytesToFloats(SecureBox.decrypt(c.getBlob(4))), ink))
                }
            }
        }
    }
}
