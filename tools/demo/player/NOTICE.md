# Vendored player

`termshow.js`, `termshow.css`, and the two font files are copied unchanged from the
Termshow player in [Great Docs](https://github.com/posit-dev/great-docs)
(`great_docs/assets/_extensions/termshow/`, commit cdbff178, 2026-12-23).

The player is under the MIT License:

    Copyright (c) 2026 Posit Software, PBC

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

The fonts are subsets of [JetBrains Mono](https://github.com/JetBrains/JetBrainsMono),
under the SIL Open Font License 1.1.

To update, copy the four files again and change the commit above. The recorder writes
version 2 manifests (see Great Docs' `42-termshow-file-formats.qmd`).
