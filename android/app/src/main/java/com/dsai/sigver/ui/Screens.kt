package com.dsai.sigver.ui

import android.graphics.Bitmap
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowForward
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.History
import androidx.compose.material.icons.rounded.Lightbulb
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.People
import androidx.compose.material.icons.rounded.PersonAddAlt1
import androidx.compose.material.icons.rounded.PersonSearch
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material.icons.rounded.VerifiedUser
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TextField
import androidx.compose.material3.TextFieldDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.scale
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.PathParser
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.NavController
import androidx.navigation.NavGraph.Companion.findStartDestination
import androidx.navigation.NavType
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import androidx.navigation.navArgument
import com.dsai.sigver.MainViewModel
import com.dsai.sigver.data.Capture
import com.dsai.sigver.data.Client
import com.dsai.sigver.data.Match
import kotlinx.coroutines.launch
import java.text.DateFormat
import java.util.Date

@Composable
fun AppRoot() {
    SignatureTheme {
        val vm: MainViewModel = viewModel()
        val nav = rememberNavController()
        NavHost(nav, startDestination = "home") {
            composable("home") { HomeScreen(vm, nav) }
            composable("clients") { ClientsScreen(vm, nav) }
            composable("activity") { ActivityScreen(vm, nav) }
            composable("enroll") { EnrollScreen(vm, nav) }
            composable("identify") { IdentifyScreen(vm, nav) }
            composable("verify?client={client}", arguments = listOf(navArgument("client") { type = NavType.LongType; defaultValue = -1L })) {
                VerifyScreen(vm, nav, it.arguments?.getLong("client")?.takeIf { id -> id >= 0 })
            }
            composable("client/{id}", arguments = listOf(navArgument("id") { type = NavType.LongType })) {
                ClientDetailScreen(vm, nav, it.arguments!!.getLong("id"))
            }
            composable("settings") { SettingsScreen(vm, nav) }
        }
    }
}

private fun NavController.toTab(t: Tab) = navigate(t.name.lowercase()) {
    popUpTo(graph.findStartDestination().id) { saveState = true }
    launchSingleTop = true
    restoreState = true
}

@Composable
private fun TabNav(nav: NavController, current: Tab) = BottomNav(current) { nav.toTab(it) }

// ================================================================ logo

private const val LOGO_SIG = "M31 62 C35 45 43 36 46 43 C49 50 41 63 46 64 C51 65 54 47 58 47 C62 47 58 60 63 60 C68 60 71 50 77 48"

/** The app mark: mint seal, dark signature, teal underline (same drawing as the launcher icon and the splash). */
@Composable
fun LogoMark(size: Dp) {
    val sig = remember { PathParser().parsePathString(LOGO_SIG).toPath() }
    Canvas(Modifier.size(size)) {
        drawPath(cookiePath(this.size.minDimension), Color(0xFF9FF2E2))
        val s = this.size.minDimension / 108f
        scale(s, pivot = Offset.Zero) {
            drawPath(sig, Color(0xFF00201C), style = Stroke(6f, cap = StrokeCap.Round, join = StrokeJoin.Round))
            drawLine(Color(0xFF006B5F), Offset(33f, 72f), Offset(75f, 72f), 4f, StrokeCap.Round)
        }
    }
}

// ================================================================ home

@Composable
private fun HomeScreen(vm: MainViewModel, nav: NavController) {
    val ready = vm.engine != null
    val hasClients = vm.clients.isNotEmpty()
    val cs = MaterialTheme.colorScheme
    var thumbs by remember { mutableStateOf<Map<Long, Bitmap?>>(emptyMap()) }
    LaunchedEffect(vm.clients, ready) {
        if (ready) thumbs = vm.work { e -> vm.clients.take(8).associate { it.id to e.referenceImages(it.id).firstOrNull() } }
    }
    AppPage(
        "Signature ID", onBack = null, large = true,
        leading = { LogoMark(52.dp) },
        subtitle = when {
            vm.initError != null -> "The model could not be loaded"
            !ready -> "Getting ready…"
            else -> "${vm.clients.size} ${if (vm.clients.size == 1) "client" else "clients"} · works offline"
        },
        actions = { FilledTonalIconButton({ nav.navigate("settings") }) { Icon(Icons.Rounded.Tune, "Settings") } },
        navBar = { TabNav(nav, Tab.Home) },
    ) {
        vm.initError?.let { Panel(color = AppTheme.palette.badContainer) { Text(it, color = AppTheme.palette.onBadContainer) } }

        // hero: the main task
        val canCheck = ready && hasClients
        Row(
            Modifier.fillMaxWidth().clip(RoundedCornerShape(32.dp)).background(cs.primaryContainer)
                .alpha(if (canCheck) 1f else 0.55f)
                .clickable(enabled = canCheck) { nav.navigate("verify") }.padding(22.dp),
            verticalAlignment = Alignment.Bottom,
        ) {
            Column(Modifier.weight(1f)) {
                Text("Verify a\nsignature", style = MaterialTheme.typography.headlineSmall, color = cs.onPrimaryContainer)
                Spacer(Modifier.height(6.dp))
                Text(if (hasClients) "Against a client on file" else "Enroll a client first", style = MaterialTheme.typography.bodyMedium,
                    color = cs.onPrimaryContainer.copy(alpha = 0.8f))
            }
            Box(Modifier.size(64.dp).clip(RoundedCornerShape(22.dp)).background(cs.primary), contentAlignment = Alignment.Center) {
                Icon(Icons.AutoMirrored.Rounded.ArrowForward, null, tint = cs.onPrimary, modifier = Modifier.size(28.dp))
            }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            HomeTile(Icons.Rounded.PersonSearch, "Identify signer", cs.tertiaryContainer, cs.onTertiaryContainer, canCheck, Modifier.weight(1f)) {
                nav.navigate("identify")
            }
            HomeTile(Icons.Rounded.PersonAddAlt1, "Enroll client", cs.secondaryContainer, cs.onSecondaryContainer, ready, Modifier.weight(1f)) {
                nav.navigate("enroll")
            }
        }

        SectionTitle("Clients", trailing = {
            if (hasClients) TextButton({ nav.toTab(Tab.Clients) }) { Text("All ${vm.clients.size}", style = MaterialTheme.typography.labelLarge) }
        })
        if (!hasClients) Panel { EmptyState(Icons.Rounded.People, "No clients yet", "Enroll a client with three photos of their signature.") }
        else Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            vm.clients.take(8).forEachIndexed { i, c ->
                Box(Modifier.width(if (i == 0) 220.dp else 150.dp).clip(RoundedCornerShape(28.dp)).clickable { nav.navigate("client/${c.id}") }) {
                    SigTile(thumbs[c.id], Modifier.fillMaxWidth().padding(bottom = 0.dp), height = 132.dp, shape = RoundedCornerShape(28.dp), placeholder = "")
                    Text(c.name, style = MaterialTheme.typography.titleSmall, color = Color(0xFF16201D), maxLines = 1, overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.align(Alignment.BottomStart).padding(start = 16.dp, end = 12.dp, bottom = 12.dp))
                }
            }
        }

        SectionTitle("Recent", trailing = {
            if (vm.events.size > 3) TextButton({ nav.toTab(Tab.Activity) }) { Text("See all", style = MaterialTheme.typography.labelLarge) }
        })
        if (vm.events.isEmpty()) Panel { EmptyState(Icons.Rounded.History, "No checks yet", "Verifications and identifications appear here.") }
        else ExpressiveList {
            val ev = vm.events.take(3)
            ev.forEachIndexed { i, e ->
                ListItemX(i, ev.size, e.clientName, eventSubtitle(e), lead = { StatusLead(e) },
                    trailing = { Text(fmt2(e.score), style = MaterialTheme.typography.titleSmall.merge(Numeric)) },
                    onClick = e.clientId?.let { id -> { nav.navigate("client/$id") } })
            }
        }
    }
}

@Composable
private fun HomeTile(icon: ImageVector, title: String, bg: Color, fg: Color, enabled: Boolean, modifier: Modifier, onClick: () -> Unit) {
    Column(
        modifier.height(108.dp).clip(RoundedCornerShape(28.dp)).background(bg).alpha(if (enabled) 1f else 0.55f)
            .clickable(enabled = enabled, onClick = onClick).padding(18.dp),
        verticalArrangement = Arrangement.SpaceBetween,
    ) {
        Icon(icon, null, tint = fg, modifier = Modifier.size(26.dp))
        Text(title, style = MaterialTheme.typography.titleMedium, color = fg)
    }
}

// ================================================================ clients

@Composable
private fun ClientsScreen(vm: MainViewModel, nav: NavController) {
    var q by remember { mutableStateOf("") }
    val list = vm.clients.filter { q.isBlank() || it.name.contains(q, true) || it.externalId.contains(q, true) }
    AppPage(
        "Clients", onBack = null, large = true, subtitle = "${vm.clients.size} enrolled",
        actions = { FilledTonalIconButton({ nav.navigate("enroll") }) { Icon(Icons.Rounded.Add, "Enroll a new client") } },
        navBar = { TabNav(nav, Tab.Clients) },
    ) {
        if (vm.clients.isEmpty()) {
            EmptyState(Icons.Rounded.People, "No clients yet", "Each client needs three photos of their signature.")
            PrimaryButton("Enroll a client", { nav.navigate("enroll") }, Modifier.fillMaxWidth(), icon = Icons.Rounded.PersonAddAlt1)
        } else {
            SearchField(q) { q = it }
            Spacer(Modifier.height(4.dp))
            if (list.isEmpty()) EmptyState(Icons.Rounded.Search, "No client found", "Try another name or account number.")
            else ExpressiveList { list.forEachIndexed { i, c -> ClientItem(c, i, list.size) { nav.navigate("client/${c.id}") } } }
        }
    }
}

@Composable
private fun ClientItem(c: Client, index: Int, count: Int, trailing: (@Composable () -> Unit)? = null, onClick: () -> Unit) {
    ListItemX(
        index, count, c.name,
        listOf(c.externalId, "Enrolled " + DateFormat.getDateInstance(DateFormat.MEDIUM).format(Date(c.created))).filter { it.isNotBlank() }.joinToString(" · "),
        lead = { Avatar(c.name) }, trailing = trailing, onClick = onClick,
    )
}

@Composable
private fun SearchField(q: String, onChange: (String) -> Unit) {
    TextField(
        q, onChange, placeholder = { Text("Search name or account") }, singleLine = true, modifier = Modifier.fillMaxWidth(),
        leadingIcon = { Icon(Icons.Rounded.Search, null) }, shape = CircleShape,
        colors = TextFieldDefaults.colors(
            focusedContainerColor = MaterialTheme.colorScheme.surfaceContainerHigh, unfocusedContainerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            focusedIndicatorColor = Color.Transparent, unfocusedIndicatorColor = Color.Transparent,
        ),
    )
}

@Composable
private fun ClientDetailScreen(vm: MainViewModel, nav: NavController, id: Long) {
    val scope = rememberCoroutineScope()
    val client = vm.clients.firstOrNull { it.id == id }
    var images by remember { mutableStateOf<List<Bitmap>?>(null) }
    var confirm by remember { mutableStateOf(false) }
    LaunchedEffect(id) { images = vm.work { it.referenceImages(id) } }
    if (client == null) {
        AppPage("Client", onBack = { nav.popBackStack() }) { EmptyState(Icons.Rounded.People, "Client not found", "It may have been deleted.") }
        return
    }
    AppPage(
        client.name, onBack = { nav.popBackStack() }, large = true,
        subtitle = listOf(client.externalId, "Enrolled " + DateFormat.getDateInstance(DateFormat.LONG).format(Date(client.created)))
            .filter { it.isNotBlank() }.joinToString(" · "),
        actions = { IconButton({ confirm = true }) { Icon(Icons.Rounded.DeleteOutline, "Delete client") } },
        bottomBar = { PrimaryButton("Verify a signature", { nav.navigate("verify?client=$id") }, Modifier.fillMaxWidth(), icon = Icons.Rounded.VerifiedUser) },
    ) {
        SectionTitle("Enrolled samples")
        val imgs = images
        if (imgs == null) SigTile(null, Modifier.fillMaxWidth(), busy = true)
        else imgs.forEachIndexed { i, b -> SigTile(b, Modifier.fillMaxWidth(), caption = "Sample ${i + 1}", height = 112.dp) }

        val history = vm.events.filter { it.clientId == id }
        SectionTitle("Recent checks")
        if (history.isEmpty()) Text("No checks for this client yet.", style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(start = 4.dp))
        else ExpressiveList {
            val h = history.take(5)
            h.forEachIndexed { i, e -> ListItemX(i, h.size, eventSubtitle(e).substringBefore(" ·"), ago(e.time), lead = { StatusLead(e) },
                trailing = { Text(fmt2(e.score), style = MaterialTheme.typography.titleSmall.merge(Numeric)) }) }
        }
    }
    if (confirm) AlertDialog(
        onDismissRequest = { confirm = false },
        title = { Text("Delete ${client.name}?") },
        text = { Text("Their enrolled signature samples are removed from this phone. This can't be undone.") },
        confirmButton = { TextButton({ scope.launch { vm.work { it.delete(id) }; vm.refresh(); nav.popBackStack() } }) {
            Text("Delete", color = MaterialTheme.colorScheme.error) } },
        dismissButton = { TextButton({ confirm = false }) { Text("Cancel") } },
    )
}

// ================================================================ activity

@Composable
private fun ActivityScreen(vm: MainViewModel, nav: NavController) {
    AppPage("Activity", onBack = null, large = true, subtitle = "Latest checks on this phone", navBar = { TabNav(nav, Tab.Activity) }) {
        if (vm.events.isEmpty()) EmptyState(Icons.Rounded.History, "No checks yet", "Results of Verify and Identify are listed here.")
        else ExpressiveList {
            vm.events.forEachIndexed { i, e ->
                ListItemX(i, vm.events.size, e.clientName, eventSubtitle(e), lead = { StatusLead(e) },
                    trailing = { Text(fmt2(e.score), style = MaterialTheme.typography.titleSmall.merge(Numeric)) },
                    onClick = e.clientId?.let { id -> { nav.navigate("client/$id") } })
            }
        }
        Spacer(Modifier.height(4.dp))
        Note(Icons.Rounded.Lock, "Only the outcome of each check is kept. Photos of checked signatures are never stored.")
    }
}

// ================================================================ verify

@Composable
private fun VerifyScreen(vm: MainViewModel, nav: NavController, preselected: Long?) {
    val scope = rememberCoroutineScope()
    var selected by remember { mutableStateOf(vm.clients.firstOrNull { it.id == preselected }) }
    var cap by remember { mutableStateOf<Capture?>(null) }
    var busy by remember { mutableStateOf(false) }
    var error by remember { mutableStateOf<String?>(null) }
    var result by remember { mutableStateOf<Match?>(null) }
    var closest by remember { mutableStateOf<Bitmap?>(null) }
    var labelled by remember { mutableStateOf<String?>(null) }

    val launcher = rememberCapture(vm) { bmp ->
        val sel = selected ?: return@rememberCapture
        scope.launch {
            busy = true; error = null; result = null; closest = null; labelled = null
            vm.capture(bmp).onSuccess { c ->
                cap = c
                val (m, ref) = vm.work { e -> val m = e.verify(sel.id, c.emb); e.logEvent("verify", m); m to e.closestReference(sel.id, c.emb) }
                result = m; closest = ref
                vm.refresh()
            }.onFailure { cap = null; error = it.message }
            busy = false
        }
    }

    val sel = selected
    if (sel == null) {
        ClientPicker(vm, onBack = { nav.popBackStack() }) { selected = it }
        return
    }
    val m = result
    AppPage(
        "Verify", onBack = { nav.popBackStack() },
        bottomBar = if (m != null) ({
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlineButton("Done", { nav.popBackStack() })
                PrimaryButton("Check another", { result = null; cap = null; closest = null; launcher.camera() }, Modifier.weight(1f))
            }
        }) else null,
    ) {
        Row(
            Modifier.fillMaxWidth().clip(CircleShape).background(MaterialTheme.colorScheme.surfaceContainerHigh)
                .padding(start = 12.dp, end = 8.dp, top = 12.dp, bottom = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Avatar(sel.name)
            Spacer(Modifier.width(12.dp))
            Column(Modifier.weight(1f)) {
                Text(sel.name, style = MaterialTheme.typography.titleSmall, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Text(sel.externalId.ifBlank { "Claimed signer" }, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            if (preselected == null) TextButton({ selected = null; result = null; cap = null }) { Text("Change", style = MaterialTheme.typography.labelLarge) }
        }
        if (m == null) {
            SectionTitle("Signature to check")
            SigTile(cap?.preview, Modifier.fillMaxWidth(), height = 170.dp, busy = busy || launcher.busy,
                placeholder = "Photograph the signature on the document", shape = RoundedCornerShape(28.dp))
            Spacer(Modifier.height(4.dp))
            CaptureButtons(launcher, enabled = !busy)
            error?.let { Note(Icons.Rounded.WarningAmber, it, MaterialTheme.colorScheme.error) }
        } else {
            val first = sel.name.substringBefore(' ')
            VerdictHeader(
                if (m.accepted) Verdict.Match else Verdict.NoMatch,
                if (m.accepted) "It's a match" else "Not a match",
                if (m.accepted) "Consistent with $first's signature on file." else "Don't accept it. Ask for a new signature or confirm identity another way.",
            )
            ComparePair(cap?.preview, closest)
            ScoreCard(m.score, vm.engine?.threshold ?: 0f, m.accepted, "${pct(m.confidence)} same writer")
            ExpressiveList {
                InfoItem(0, 2, "Decision mode", if (vm.engine?.strict == true) "Strict" else "Balanced")
                InfoItem(1, 2, "Checked on this phone in", "${cap?.ms ?: 0} ms")
            }
            val c = cap
            if (vm.engine?.testMode == true && c != null) Panel {
                val done = labelled
                if (done == null) {
                    Text("Test mode: who really signed this?", style = MaterialTheme.typography.titleSmall)
                    Spacer(Modifier.height(10.dp))
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        fun label(kind: String) = scope.launch { vm.work { it.saveTestSample(sel, kind, c) }; labelled = kind }
                        SecondaryButton("$first, genuine", { label("genuine") }, Modifier.weight(1f))
                        OutlineButton("A forgery", { label("forgery") })
                    }
                } else Note(Icons.Rounded.Check, "Saved to the test set as ${if (done == "genuine") "a genuine signature" else "a forgery"} of $first.")
            }
        }
    }
}

@Composable
private fun VerdictHeader(v: Verdict, title: String, body: String) {
    Column(Modifier.fillMaxWidth().padding(top = 12.dp, bottom = 8.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        VerdictSeal(v)
        Spacer(Modifier.height(14.dp))
        Text(title, style = MaterialTheme.typography.headlineMedium, textAlign = TextAlign.Center)
        Spacer(Modifier.height(6.dp))
        Text(body, style = MaterialTheme.typography.bodyLarge, color = MaterialTheme.colorScheme.onSurfaceVariant, textAlign = TextAlign.Center,
            modifier = Modifier.padding(horizontal = 12.dp))
    }
}

@Composable
private fun ComparePair(checked: Bitmap?, reference: Bitmap?, refCaption: String = "Closest on file") {
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        SigTile(checked, Modifier.weight(1f), caption = "This signature")
        SigTile(reference, Modifier.weight(1f), caption = refCaption, placeholder = "—")
    }
}

@Composable
private fun ClientPicker(vm: MainViewModel, onBack: () -> Unit, onPick: (Client) -> Unit) {
    var q by remember { mutableStateOf("") }
    val list = vm.clients.filter { q.isBlank() || it.name.contains(q, true) || it.externalId.contains(q, true) }
    AppPage("Verify", onBack = onBack, subtitle = "Whose signature should this be?") {
        SearchField(q) { q = it }
        Spacer(Modifier.height(4.dp))
        if (list.isEmpty()) EmptyState(Icons.Rounded.Search, "No client found", "Check the spelling, or enroll the client first.")
        else ExpressiveList { list.forEachIndexed { i, c -> ClientItem(c, i, list.size) { onPick(c) } } }
    }
}

// ================================================================ identify

@Composable
private fun IdentifyScreen(vm: MainViewModel, nav: NavController) {
    val scope = rememberCoroutineScope()
    var cap by remember { mutableStateOf<Capture?>(null) }
    var busy by remember { mutableStateOf(false) }
    var error by remember { mutableStateOf<String?>(null) }
    var ranking by remember { mutableStateOf<List<Match>?>(null) }
    var closest by remember { mutableStateOf<Bitmap?>(null) }
    val launcher = rememberCapture(vm) { bmp ->
        scope.launch {
            busy = true; error = null; ranking = null; closest = null
            vm.capture(bmp).onSuccess { c ->
                cap = c
                val (r, ref) = vm.work { e ->
                    val r = e.identify(c.emb); e.logEvent("identify", r.firstOrNull())
                    r to r.firstOrNull()?.let { e.closestReference(it.client.id, c.emb) }
                }
                ranking = r; closest = ref
                vm.refresh()
            }.onFailure { cap = null; error = it.message }
            busy = false
        }
    }
    val r = ranking
    AppPage(
        "Identify", onBack = { nav.popBackStack() },
        subtitle = if (r == null) "Find who signed, among ${vm.clients.size} clients" else null,
        bottomBar = if (r != null) ({
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlineButton("Done", { nav.popBackStack() })
                PrimaryButton("Identify another", { ranking = null; cap = null; closest = null; launcher.camera() }, Modifier.weight(1f))
            }
        }) else null,
    ) {
        if (r == null) {
            SigTile(cap?.preview, Modifier.fillMaxWidth(), height = 170.dp, busy = busy || launcher.busy,
                placeholder = "Photograph the signature on the document", shape = RoundedCornerShape(28.dp))
            Spacer(Modifier.height(4.dp))
            CaptureButtons(launcher, enabled = !busy)
            error?.let { Note(Icons.Rounded.WarningAmber, it, MaterialTheme.colorScheme.error) }
        } else {
            val top = r.firstOrNull()
            if (top != null && top.accepted) VerdictHeader(Verdict.Match, top.client.name, "Best match among ${vm.clients.size} clients.")
            else VerdictHeader(Verdict.Unknown, "Unknown signer", "No enrolled client is close enough to this signature.")
            if (top != null) {
                ComparePair(cap?.preview, closest, refCaption = top.client.name.substringBefore(' '))
                ScoreCard(top.score, vm.engine?.threshold ?: 0f, top.accepted, "${pct(top.confidence)} same writer")
            }
            val others = r.drop(if (top?.accepted == true) 1 else 0).take(4)
            if (others.isNotEmpty()) {
                SectionTitle(if (top?.accepted == true) "Other candidates" else "Closest clients")
                ExpressiveList {
                    others.forEachIndexed { i, m ->
                        Row(
                            Modifier.fillMaxWidth().clip(itemShape(i, others.size)).background(MaterialTheme.colorScheme.surfaceContainerLow)
                                .padding(horizontal = 16.dp, vertical = 14.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Avatar(m.client.name, 40.dp)
                            Spacer(Modifier.width(14.dp))
                            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                Text(m.client.name, style = MaterialTheme.typography.titleSmall, maxLines = 1, overflow = TextOverflow.Ellipsis)
                                WavyMeter(m.score, vm.engine?.threshold ?: 0f, m.accepted, compact = true)
                            }
                            Spacer(Modifier.width(14.dp))
                            Text(fmt2(m.score), style = MaterialTheme.typography.titleSmall.merge(Numeric))
                        }
                    }
                }
            }
        }
    }
}

// ================================================================ enroll

@Composable
private fun EnrollScreen(vm: MainViewModel, nav: NavController) {
    val scope = rememberCoroutineScope()
    var name by remember { mutableStateOf("") }
    var extId by remember { mutableStateOf("") }
    val caps = remember { mutableStateListOf<Capture?>(null, null, null) }
    var busySlot by remember { mutableStateOf(-1) }
    var target by remember { mutableStateOf(0) }  // slot the next photo goes to
    var error by remember { mutableStateOf<String?>(null) }
    var saving by remember { mutableStateOf(false) }
    var check by remember { mutableStateOf<Pair<Float, Int>?>(null) }
    var confirmOdd by remember { mutableStateOf(false) }
    val minSim = vm.engine?.config?.enrollMinRefSim ?: 0.5f

    LaunchedEffect(caps.toList()) {
        val c = caps.filterNotNull()
        check = if (c.size == 3) vm.work { e ->
            val sims = Array(3) { i -> FloatArray(3) { j -> if (i == j) 1f else com.dsai.sigver.ml.Embedder.dot(c[i].emb, c[j].emb) } }
            e.consistency(c) to (0 until 3).minBy { i -> sims[i].sum() }
        } else null
    }
    val launcher = rememberCapture(vm) { bmp ->
        val slot = target
        scope.launch {
            busySlot = slot; error = null
            vm.capture(bmp).onSuccess { caps[slot] = it; target = caps.indexOfFirst { c -> c == null }.let { n -> if (n < 0) slot else n } }
                .onFailure { error = it.message }
            busySlot = -1
        }
    }
    fun save() = scope.launch {
        saving = true
        vm.work { it.enroll(name, extId, caps.filterNotNull()) }
        vm.refresh(); saving = false; nav.popBackStack()
    }

    val done = caps.count { it != null }
    val odd = check?.takeIf { it.first < minSim }
    AppPage(
        "New client", onBack = { nav.popBackStack() },
        bottomBar = {
            PrimaryButton("Save client", { if (odd != null) confirmOdd = true else save() }, Modifier.fillMaxWidth(),
                enabled = name.isNotBlank() && done == 3, busy = saving)
        },
    ) {
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.padding(horizontal = 4.dp)) {
            listOf(name.isNotBlank(), done >= 2, done == 3).forEach { on ->
                Box(Modifier.weight(1f).height(6.dp).clip(CircleShape)
                    .background(if (on) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.surfaceContainerHighest))
            }
        }
        SectionTitle("Who is this?")
        FormField(name, { name = it }, "Full name")
        FormField(extId, { extId = it }, "Account number (optional)")

        SectionTitle("Signature samples", trailing = {
            Text("$done of 3", style = MaterialTheme.typography.labelLarge.merge(Numeric), color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.padding(end = 4.dp))
        })
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            for (i in 0 until 3) SampleSlot(i, caps[i], busySlot == i, selected = target == i, flagged = odd?.second == i, modifier = Modifier.weight(1f)) {
                target = i
            }
        }
        Spacer(Modifier.height(4.dp))
        CaptureButtons(launcher, enabled = busySlot < 0, scanLabel = if (caps[target] == null) "Photo for sample ${target + 1}" else "Retake sample ${target + 1}")
        error?.let { Note(Icons.Rounded.WarningAmber, it, MaterialTheme.colorScheme.error) }
        check?.let { (sim, _) ->
            if (odd != null) Panel(color = AppTheme.palette.unknownContainer) {
                Note(Icons.Rounded.WarningAmber, "Sample ${odd.second + 1} looks different from the others (${fmt2(sim)}). Retake it if the photo or crop is wrong.",
                    AppTheme.palette.onUnknownContainer)
            } else Panel(color = AppTheme.palette.okContainer) {
                Note(Icons.Rounded.Check, "The three samples are consistent (${fmt2(sim)}).", AppTheme.palette.onOkContainer)
            }
        }
        Panel { Note(Icons.Rounded.Lightbulb, "Ask the client to sign three separate times on plain white paper, then photograph each one. Fit the crop box around the ink.") }
    }
    if (confirmOdd) AlertDialog(
        onDismissRequest = { confirmOdd = false },
        title = { Text("Save with an inconsistent sample?") },
        text = { Text("One sample looks different from the others. Verification for this client may be less reliable.") },
        confirmButton = { TextButton({ confirmOdd = false; save() }) { Text("Save anyway") } },
        dismissButton = { TextButton({ confirmOdd = false }) { Text("Retake") } },
    )
}

@Composable
private fun SampleSlot(i: Int, cap: Capture?, busy: Boolean, selected: Boolean, flagged: Boolean, modifier: Modifier, onClick: () -> Unit) {
    val cs = MaterialTheme.colorScheme
    val p = AppTheme.palette
    val shape = RoundedCornerShape(24.dp)
    val ring = when { flagged -> p.unknown; selected -> cs.primary; else -> Color.Transparent }
    Box(
        modifier.height(132.dp).clip(shape).background(if (cap == null) cs.surfaceContainerHigh else p.tile)
            .border(BorderStroke(2.5.dp, ring), shape).clickable(onClick = onClick),
    ) {
        when {
            busy -> CircularProgressIndicator(Modifier.align(Alignment.Center).size(26.dp), strokeWidth = 2.5.dp)
            cap != null -> Image(
                cap.preview.asImageBitmap(), null, colorFilter = inkFilter(p.tile, Color(0xFF16201D)), contentScale = ContentScale.Fit,
                modifier = Modifier.fillMaxSize().padding(start = 8.dp, end = 8.dp, top = 12.dp, bottom = 34.dp),
            )
            else -> Text("Empty", style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant, modifier = Modifier.align(Alignment.Center))
        }
        Text("${i + 1}", style = MaterialTheme.typography.titleSmall, color = if (cap == null) cs.onSurface else Color(0xFF16201D),
            modifier = Modifier.align(Alignment.BottomStart).padding(start = 12.dp, bottom = 10.dp))
        if (cap != null && !flagged) Box(
            Modifier.align(Alignment.BottomEnd).padding(10.dp).size(22.dp).clip(CircleShape).background(p.ok),
            contentAlignment = Alignment.Center,
        ) { Icon(Icons.Rounded.Check, null, tint = Color.White, modifier = Modifier.size(15.dp)) }
    }
}

@Composable
private fun FormField(value: String, onChange: (String) -> Unit, label: String) {
    TextField(
        value, onChange, label = { Text(label) }, singleLine = true, modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(topStart = 16.dp, topEnd = 16.dp),
        keyboardOptions = KeyboardOptions(imeAction = ImeAction.Next),
        colors = TextFieldDefaults.colors(
            focusedContainerColor = MaterialTheme.colorScheme.surfaceContainerHigh, unfocusedContainerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
        ),
    )
}

// ================================================================ settings

@Composable
private fun SettingsScreen(vm: MainViewModel, nav: NavController) {
    val e = vm.engine ?: return
    val scope = rememberCoroutineScope()
    var strict by remember { mutableStateOf(e.strict) }
    var testMode by remember { mutableStateOf(e.testMode) }
    var parity by remember { mutableStateOf<String?>(null) }
    var confirmClear by remember { mutableStateOf(false) }
    AppPage("Settings", onBack = { nav.popBackStack() }) {
        SectionTitle("Decision mode")
        ExpressiveList {
            ModeOption(0, "Balanced", "Accepts the real client reliably. A very skilled copy can still pass.", "Needs ${fmt2(e.config.threshold)}", !strict) {
                strict = false; e.strict = false
            }
            ModeOption(1, "Strict", "Rejects more copies, but sometimes the real client too. Ask for a second signature if that happens.",
                "Needs ${fmt2(e.config.thresholdStrict)}", strict) { strict = true; e.strict = true }
        }

        SectionTitle("Privacy")
        Panel {
            Note(Icons.Rounded.Lock, "Everything runs on this phone and nothing is uploaded. Samples are encrypted with a key kept in the Android Keystore.")
            Spacer(Modifier.height(12.dp))
            Note(Icons.Rounded.History, "The activity list keeps only each check's outcome, never the photo.")
            Spacer(Modifier.height(6.dp))
            TextButton({ confirmClear = true }, enabled = vm.events.isNotEmpty()) { Text("Clear activity", style = MaterialTheme.typography.labelLarge) }
        }

        SectionTitle("Model")
        ExpressiveList {
            InfoItem(0, 3, "Version", e.config.version)
            InfoItem(1, 3, "Signature code size", "${e.config.embDim} numbers")
            InfoItem(2, 3, "Average check time", if (e.avgInferenceMs > 0) "${e.avgInferenceMs} ms" else "—")
        }

        SectionTitle("Research tools")
        Panel {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("Test mode", style = MaterialTheme.typography.titleSmall)
                    Text("Saves enrollment samples under each client, and after every Verify asks whether it was really them or a forgery. Used to measure accuracy.",
                        style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                Spacer(Modifier.width(12.dp))
                androidx.compose.material3.Switch(testMode, { testMode = it; e.testMode = it })
            }
            Spacer(Modifier.height(14.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("Parity test", style = MaterialTheme.typography.titleSmall)
                    Text("Runs the bundled test images to compare with the Python pipeline.", style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                TextButton({ scope.launch { parity = runCatching { vm.work { it.runParity().absolutePath } }.getOrElse { "failed: ${it.message}" } } }) {
                    Text("Run", style = MaterialTheme.typography.labelLarge)
                }
            }
            parity?.let { Text("Saved to $it", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
        }

        SectionTitle("About")
        Panel(padding = PaddingValues(20.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                LogoMark(44.dp)
                Spacer(Modifier.width(14.dp))
                Column {
                    Text("Signature ID", style = MaterialTheme.typography.titleMedium)
                    Text("Offline signature verification · Figtree typeface (OFL)", style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
        }
    }
    if (confirmClear) AlertDialog(
        onDismissRequest = { confirmClear = false },
        title = { Text("Clear activity?") },
        text = { Text("The list of past checks is removed. Enrolled clients are kept.") },
        confirmButton = { TextButton({ vm.clearEvents(); confirmClear = false }) { Text("Clear") } },
        dismissButton = { TextButton({ confirmClear = false }) { Text("Cancel") } },
    )
}

@Composable
private fun ModeOption(index: Int, title: String, body: String, meta: String, selected: Boolean, onSelect: () -> Unit) {
    val cs = MaterialTheme.colorScheme
    Row(
        Modifier.fillMaxWidth().clip(itemShape(index, 2)).background(if (selected) cs.secondaryContainer else cs.surfaceContainerLow)
            .clickable(onClick = onSelect).padding(start = 6.dp, end = 18.dp, top = 12.dp, bottom = 14.dp),
        verticalAlignment = Alignment.Top,
    ) {
        RadioButton(selected, onSelect)
        Column(Modifier.padding(top = 10.dp)) {
            Text(title, style = MaterialTheme.typography.titleSmall)
            Spacer(Modifier.height(2.dp))
            Text(body, style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant)
            Spacer(Modifier.height(6.dp))
            Text(meta, style = MaterialTheme.typography.labelMedium.merge(Numeric), color = cs.onSurfaceVariant)
        }
    }
}
