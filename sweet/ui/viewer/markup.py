"""Text put in the viewer's markup."""


def escape(text: str) -> str:
    """`text` as markup that shows it as it is.

    Rich's and Textual's `escape` only escape a bracket that opens a tag Rich would read,
    but Textual's markup reads more as tags (`[CODE]`, `[S]`, `[$x]`) and drops them, so this
    escapes every bracket.
    """
    return text.replace("[", r"\[")
