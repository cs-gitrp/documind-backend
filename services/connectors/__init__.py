"""
Connectors (plans/connectors-plan.pdf): a link to an app that gives DocuMind's assistant tools there, each under
the owner's rule.

  * read: search and fetch content; answers cite it with a link back. Rule: Allowed or Off.
  * import: copy something into the library. Rule: Allowed or Off.
  * act: create or change something in the app. Rule: Ask first or Off. It only ever runs from the person's own
    click on a preview, never because of text the assistant read (so a page can't make DocuMind act).

The catalogue lists every app the Connectors page shows: ones you can connect (Notion, the pilot), sources that
already work elsewhere in DocuMind (Drive, Dropbox, links, the extension, AI assistants), and planned ones.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from services import features

features.register("connectors", default=True)


@dataclass(frozen=True)
class Tool:
    id: str
    label: str
    kind: str              # read | import | act
    default: str           # on | ask | off
    detail: str = ""


@dataclass(frozen=True)
class Connector:
    id: str
    name: str
    category: str          # notes | files | work | code | web | ai
    status: str            # connect | builtin | planned
    summary: str
    how: str
    sees: str
    tools: tuple[Tool, ...] = field(default_factory=tuple)
    mcp_url: str | None = None
    open_in: str | None = None          # builtin: where in the web app it lives
    phase: str | None = None            # planned: which roadmap step


NOTION_URL = "https://mcp.notion.com/mcp"

CATALOG: tuple[Connector, ...] = (
    Connector("notion", "Notion", "notes", "connect",
              "Answer from the pages you share, import them, and save answers as new pages.",
              "Notion's official MCP server. DocuMind registers itself while you sign in, so there's no key to create.",
              "The pages you can open in Notion, through your own sign-in",
              (Tool("search", "Search your pages", "read", "on", "Find pages by title and content"),
               Tool("read", "Read pages to answer", "read", "on", "When your document doesn't cover a question, look in Notion and cite the page"),
               Tool("import", "Import a page", "import", "on", "Copy a page into your library, kept and searchable"),
               Tool("create", "Save an answer as a page", "act", "ask", "Create a new page from an answer, after you approve the preview")),
              mcp_url=NOTION_URL),
    Connector("drive", "Google Drive", "files", "builtin", "Pick PDFs, Word files, Docs and Slides to add to your library.",
              "Google Picker with access only to the files you pick", "Only the files you pick", open_in="/documents"),
    Connector("dropbox", "Dropbox", "files", "builtin", "Pick files from Dropbox to add to your library.",
              "Dropbox Chooser; no Dropbox sign-in is kept", "Only the files you pick", open_in="/documents"),
    Connector("web", "Web pages and PDFs", "web", "builtin", "Paste a link and DocuMind fetches the page or PDF safely.",
              "Server fetch with an SSRF guard", "Only the link you paste", open_in="/documents"),
    Connector("extension", "Browser extension", "web", "builtin",
              "Add the page, PDF or YouTube video you're on, and ask in a side panel.",
              "The DocuMind extension for Edge, Firefox and Chrome", "The page you're on, only when you click"),
    Connector("assistants", "Claude, Cursor, VS Code", "ai", "builtin",
              "Use your library from other AI assistants: they search, cite and fact-check against it.",
              "DocuMind's MCP server, with a key you create here", "Your library, read-only"),
    Connector("calendar", "Google Calendar", "work", "planned", "Turn deadlines DocuMind finds into calendar events.",
              "Google Calendar API, events scope", "Your calendars, to add events", phase="Act in work apps"),
    Connector("linear", "Linear", "work", "planned", "Turn action items into issues, and answer from issues.",
              "Linear's official MCP server; registers itself", "Workspaces you approve", phase="Act in work apps"),
    Connector("atlassian", "Jira and Confluence", "work", "planned", "Answer from Confluence and create Jira tasks.",
              "Atlassian's official MCP server", "Sites you approve", phase="Act in work apps"),
    Connector("github", "GitHub", "code", "planned", "Read docs, issues and pull requests; open an issue from a finding.",
              "GitHub's official MCP server with DocuMind's GitHub app", "Repositories you allow", phase="Act in work apps"),
    Connector("slack", "Slack", "work", "planned", "Share an answer with its citations to a channel.",
              "Slack's official MCP server with a DocuMind Slack app", "Channels you pick", phase="Later"),
    Connector("gmail", "Gmail", "work", "planned", "Check the email you're reading against your documents.",
              "Inside Gmail through the extension, the open email only", "The open email, only when you click", phase="Inside the app"),
    Connector("docs", "Google Docs", "notes", "planned", "Fact-check the draft you're writing against your sources.",
              "Inside Google Docs through the extension", "The open document, only when you click", phase="Inside the app"),
)

BY_ID = {c.id: c for c in CATALOG}
MODES = {"read": ("on", "off"), "import": ("on", "off"), "act": ("ask", "off")}


def tool(connector: str, tool_id: str) -> Tool | None:
    c = BY_ID.get(connector)
    return next((t for t in c.tools if t.id == tool_id), None) if c else None


def rules(owner: str | None, connector: str) -> dict[str, str]:
    """Each tool's rule for this owner: the stored choice if valid, else the default."""
    from services.connectors import store

    c = BY_ID[connector]
    stored = store.rules(owner, connector) if owner else {}
    return {t.id: stored[t.id] if stored.get(t.id) in MODES[t.kind] else t.default for t in c.tools}


def mode(owner: str | None, connector: str, tool_id: str) -> str:
    return rules(owner, connector).get(tool_id, "off")


def describe(c: Connector) -> dict:
    d = asdict(c)
    d["tools"] = [{**asdict(t), "modes": list(MODES[t.kind])} for t in c.tools]
    d.pop("mcp_url", None)
    return d
