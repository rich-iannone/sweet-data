"""Demos of what's new: record Sweet's viewer from a script, as players and annotated stills.

A demo script (YAML, in `demos/`) lists scenes. Each scene opens files at a window size and
runs steps; each step presses keys, types or pastes text, clicks, or resizes the window, and
can have a caption and highlights. The recorder drives the real app headlessly (Textual's
Pilot), captures the screen after each step, and writes a page with a Termshow player per
scene and a still per captioned step. With `compare: true` a scene is also recorded from a base
git ref, and its stills show before and after. The keys a step presses show below the screen
(the player's keycast, and in the strip below each still), named as the guide names them
(`tools/keys.py`): each key of a `press`, a `type` of one character, and Cmd+V for a `paste`.

Script keys:

    title, summary          the page's heading and introduction
    base                    git ref for "before" captures (e.g. main)
    data                    a Python file whose FILES maps file names to writers
    scenes[]:
      id, title, note       anchor, heading, and paragraph
      size: [cols, rows]    window size at the start (default [100, 30])
      open: [names]         files to open (from `data`, or beside the script), or URLs
                            (like trialforge://...), opened as they are
      files: [names]        files to write to the working directory without opening them
      setup: keys           keys pressed before recording starts
      intro: seconds        how long the first screen shows (default 1.5)
      key_gap: seconds      time between the keys of a step (default 0.45)
      images: halfcell      the viewer shows images (the table panel's table, the rules
                            panel's report, or the plot panel's plot, as a PNG): the
                            recorder draws them in half cells, and stills and the player
                            show the PNG over them, as a terminal that shows images does
      rules: name           a rules file to check the files opened against (`--rules`)
      plugins: [names]      plugins' packages (folders from `data`, or beside the script, each
                            with its pyproject.toml and src/) installed for the scene, as
                            `pip install -e` would: Sweet finds them as it starts
      env: {name: value}    environment variables while it records (null: unset), like
                            SWEET_KEY_HINTS
      compare: true         also record from `base`
      steps[]:
        press: keys         key names, space-separated or a list ("right", "ctrl+s", "i")
        type: text          typed a character at a time
        paste: text         pasted into the terminal (as Cmd+V does)
        click: selector     a click on a widget
        agent: [{call: args}]
                            what an agent does: session calls as agent:claude, e.g.
                            {highlight: {column: fare, note: "…"}} or {propose_step: {step: …}}
        resize: [cols, rows]
        wait: seconds       real time to wait before the capture (background work)
        browser: true       a still of the HTML view's page (B opens it) beside the terminal's,
                            from headless Chrome; or {click: selector, size: [w, h], scheme,
                            delay, window: true}, to click on the page first (the terminal is
                            shot after), or to shoot only the window, not the whole page; or
                            {run: js, did: text}, what a person does there first
                            (double-click a cell, type, press Enter: see capture.PAGE_RUN),
                            and what the still's tag says of it
        timed: true         time each key until the grid has moved (or re-sorted) and its
                            rows on screen are loaded; the still is labeled with the total
        caption: text       the chapter label and the still's caption
        highlight: ...      a selector, or {selector|column|match|region, label, style, color}
        hold: seconds       how long the step shows (default 2.5 with a caption, else 1)
        keep_toasts: true   the toasts on screen stay (each step clears them first): one the
                            viewer showed as it opened, say
        still: false        no still for this step (or a name: the docs publish the stills
                            that have one, as `docs/assets/stills/<scene>-<name>.svg`)
        compare: false      this step's still shows only "after" (once the base has diverged)

Run: `uv run python -m tools.demo demos/r1-look.yml [--png] [--open]`.
"""
