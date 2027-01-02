# Principles

What Fourier Samples promises, and what every change keeps. [acceptance.md](acceptance.md)
lists the checks that prove it.

1. **Your library is read-only.** Fourier reads your sample folders and the Sononym and Live
   databases and never changes them. It writes only to the places in the README's "Safety and
   trust" table.
2. **Nothing you rely on is replaced until the new one passes.** A build replaces the master
   only after verify passes, and a render replaces the last one only when it finished. A
   release never changes, and a path a release put on a device keeps its audio in every later
   release; no option gets around either. A one-category build is the one exception you can
   ask for: it skips verify.
3. **Every change can be explained.** Builds are deterministic and stable: a change moves only
   the files it touches. `fourier why` answers for any file, and each build's changelog says
   what left or joined, and why.
4. **The design has opinions; which sounds are good is yours to say.** That comes from your ratings. A 4 is in and stays, a 3
   wins a close call, a 2 never comes in new, a 1 is out, and a Misfiled moves. Only
   hard limits override a rating: a file over a minute (unless the category cuts its files), damaged audio, or what a device can't
   play.
5. **One name everywhere.** A sample has the same file name on every device loaded from the
   same releases.
6. **Device facts come from the manuals.** Every value in a device profile cites a page, or
   says it's a convention or unverified.
7. **No one's library in the code.** No real pack or vendor names in the code, tests or docs,
   and no audio or trained weights shipped. What a pack holds, and how much you want of each kind, goes in your own overlay. Where one sound
   belongs is an answer in your log, never a rule.
8. **Built for one setup.** Sononym is required; Live is optional, and ratings work without
   it. macOS and Linux; no Windows. A GPU and a big library help; neither is needed.
9. **Local and plain.** No telemetry; the network is used only to install CLAP and download its
   model, when you say so. A problem is one plain line with what to do next.
10. **Few settings, strong defaults.** `devices`, plus library rules about your own packs in
    an overlay. Everything else is a constant. A new setting needs a reason a user would change
    it and plain help in `fourier config explain`.

Changing one of these is its own pull request, and the maintainer's call.
