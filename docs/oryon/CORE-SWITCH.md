# The core switch: keeping other programs off the decode cores

## Why it exists

Decode (the model writing its answer) runs on the 12 prime CPU cores and is limited by memory bandwidth and by how steadily those cores are fed. If a browser tab, Teams, Office or a background indexer wakes up on one of those cores, that decode thread stalls and, because every token waits for the slowest thread, the whole token slows down.
The fix is to move the *other* programs to the 6 performance cores, so the 12 prime cores belong to the model. That is all the switch does.

In our measurements (RESULTS.md, "The core switch"): decode at depth 0 went from 42.8 tok/s (switch OFF, three runs) to 45.2 (ON, normal user, three runs) and 44.4 (ON as administrator, seven runs), about +4-5%. The test was not interleaved enough to rule out drift, so read the size as approximate. The server prefill is mostly on the GPU and was not the target.

It helps only on chips that have both kinds of core (X2 Elite and X2 Plus). First-generation Snapdragon X chips have 12 identical cores: do not use it there.

## What it does, exactly

* One small window with a big ON/OFF button, and a tray icon.
* **ON**: every running process whose name is in the app list gets its CPU affinity set to the performance cores only (the mask `other_mask` in `oryon.json`, `0x3f` on the tested laptop) and its priority lowered to Below Normal. The list is re-checked every 3 seconds, so programs you start later are caught too.
* **OFF**, closing the window, or Exit in the tray menu: each pinned process gets its original affinity back and priority Normal.
* The switch itself also runs on the performance cores at low priority.
* It never touches `llama-*.exe`, and it only changes affinity and priority. It does not close, suspend or reconfigure anything, and it writes nothing except a small log next to the script (`llama-core-switch.log`).
* **Only while llama is running** (checkbox): when ticked, the pinning is armed but applied only while a `llama-server`, `llama-bench`, `llama-perplexity` or `llama-completion` process exists. Programs go back to all cores when the model stops.

The trade-off is real: pinned programs are limited to 6 cores and low priority while the switch is ON. A browser that you are actively using will feel slower during heavy work, which is the point; turn the switch OFF when you want the whole machine for yourself.

## Starting it

```powershell
scripts\oryon\core-switch\llama-core-switch.cmd
```

Double-click the same file in Explorer, or right-click and **Run as administrator** (see below). Starting it again replaces the running copy, which also brings back a window hidden in the tray.
The window can be made as small as an ON/OFF square (below about 120 px of height only the button is shown), dragged with the right mouse button, and minimized to the tray. Tray menu: Toggle, Edit app list, Reset window, Exit.

## Choosing which programs are pinned: the app list

The list is a plain text file, `core-switch\llama-core-switch-apps.txt`: one process name per line, without `.exe`, `*` and `?` wildcards allowed (`Dropbox*`), lines starting with `#` are comments. It ships with Office, Outlook, OneNote, Teams, Chrome, Edge, Firefox, VS Code, Slack, Zoom, Acrobat, Notion, Spotify, Dropbox, Windows Search helpers, Task Manager and common VPN clients.

You do not have to edit the file by hand. Press **Apps...** in the window (or tray menu > Edit app list...):

1. **Left side, "Running now"**: the programs that are running: those on the list first, then programs with a window, then by memory. Type in the box to filter by process or window title; tick *include background processes* to see the other background programs. Select one or several and press **Add >** (or double-click one).
2. **Right side, "Pinned list"**: the current list. Select entries and press **< Remove**. Type a name or a wildcard in the box below and press **Add name** for programs that are not running now.
3. **Save**. The change applies within 3 seconds, even while the switch is ON; a program you removed goes back to all cores at once. **Open file** opens the text file in Notepad for hand editing; **Cancel** discards the changes.

Every program is tagged with its real state, read back from Windows and refreshed every 3 seconds. Programs on the list come first.

| Color | Status | Meaning |
|---|---|---|
| Green | ON SLOW CORES | On the slow cores now. `3/5` means 3 of its 5 processes are |
| Blue | listed | On the list but not moved now, for example because the switch is OFF |
| Orange | needs admin | On the list, but Windows only lets an administrator move it. Start the switch as administrator |
| Yellow, red | press Save | Added or removed here, not saved yet |
| White | (empty) | Not on the list |

How to find what to add: open the picker while the model is decoding, look at the programs near the top of the left list (the ones with windows and the largest memory), or open Task Manager > Details and sort by CPU. Anything busy that is not the model is a candidate. Do not add the programs you need at full speed during the work (for example the editor you are typing in).

## Administrator or not

* Started normally, the switch can pin your own programs. That covers Office, browsers, chat and most things on the list.
* Started with **Run as administrator**, it can also pin system services and other users' processes (Windows Search indexer, VPN clients, Task Manager and similar). Without that, those entries are skipped and a line `CANNOT pin ...` is written to the log.
* It never changes system settings, services or the registry in either mode.

## If it does not seem to work

* The window says how many processes are pinned ("N app process(es) on cores 0-5"). If it says 0, no program from the list is running, or the names do not match: names are the process names in Task Manager > Details without `.exe`.
* `llama-core-switch.log` (next to the script) lists each pinned program and every one it could not pin, with the reason.
* Some programs reset their own affinity or are protected by Windows; the log shows them.
* A program that starts many child processes under another name (some browsers' helpers, Electron apps) may need those names added too; the picker shows them with "include background processes".
* To check by hand: Task Manager > Details > right-click a process > Set affinity.
