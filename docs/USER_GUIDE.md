# XRender

XRender makes a game look sharper than the resolution it runs at. You run the
game at a lower resolution, such as 1280x720, and XRender shows it upscaled
over your whole screen. The graphics card has less to do, so you get a
steadier frame rate and less heat. It can also turn a steady 30 fps into 60
by making the frames in between.

> **Single-player games only.** XRender doesn't change game files and doesn't
> touch the game's memory: it films the game's window and draws on top of it.
> Anti-cheat software may still object to that, and nobody has tested it. Don't
> use it with online or multiplayer games. You could lose your account.

This is a **test version**. It has only been tried on one PC (GTX 1660 Ti,
Windows 10, 60 Hz).

## What you need

- Windows 10 (version 2004 or newer) or Windows 11, 64-bit
- A graphics card with DirectX 11
- Microsoft Edge WebView2 for the settings window. Windows 11 and most
  Windows 10 PCs already have it; if the window doesn't open, install the
  "Evergreen" runtime from Microsoft.

## Start

1. Unzip the whole folder somewhere, and keep its files together.
2. Start the game. Set it to **windowed** mode at a lower resolution than
   your screen, such as 1280x720 for a 1920x1080 screen.
3. Open `XRender.exe`. Windows may warn about an unknown publisher, because
   the program isn't signed.
4. Pick the game, choose **FSR 1** as the upscaler, and press **Start**.
5. Click the game and play.

To stop, switch to the XRender window with Alt+Tab and press **Stop**.
Closing that window does not stop the upscaler; open it again to stop it.

If the game runs as administrator, start `XRender.exe` as administrator too.

### Frame generation

- **Cap the game at half your screen's refresh rate**: 30 fps on a 60 Hz
  screen. On 60 Hz it works at about 40 fps and below, and pauses above that.
- Turn off the game's **motion blur**. Blurred edges are hard to follow.
- It adds a little input delay.
- **Steady motion** evens out the movement when the game delivers its frames
  unevenly, for a little more input delay.

## Known issues

- **Uneven at 41-54 fps (on 60 Hz).** Frame generation is off there, and some
  screen refreshes have no new picture. Cap the game at 30 or let it reach 60.
- **Borderless and fullscreen modes** often stretch the game to the whole
  screen by themselves. XRender then has nothing left to upscale. Use
  windowed mode.
- **Some games change the window size** after you minimize them. If the
  picture looks different, set the resolution again.
- **Generated frames can smear** around dense text and on fast camera turns.
- **A thin yellow frame** around the game on Windows 10 comes from Windows,
  which shows it around every window being captured. The green frame is
  XRender's own; you can turn it off under "More options".
- The neural network upscaler is experimental, too slow for most games, and
  not part of this download.

## Reporting a problem

Say which game, graphics card and Windows version you use, and attach this
file. Copy it before you press Start again, because each run replaces it:

```
%LOCALAPPDATA%\io.github.mateosxhukellari.xrender\run.log
```

It holds timings, window sizes and the titles of windows you switched to
while playing. It contains no pictures. Read through it before you share it.

## License

XRender is licensed under MIT or Apache-2.0, at your option (`LICENSE-MIT`,
`LICENSE-APACHE`). FSR 1 is by AMD. Its license and those of the other
components are in `THIRD-PARTY-LICENSES.txt` and `RUST-LIBRARY-LICENSES.html`.
