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
features.register("assistant_sign_in", default=False)     # adding DocuMind inside Claude and ChatGPT: set up and checked
SIGN_IN_APPS = {"claude", "chatgpt"}                       # shown as planned until then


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
    category: str          # notes | files | chat | work | code | web | ai
    status: str            # connect | builtin | planned
    summary: str
    how: str
    sees: str
    tools: tuple[Tool, ...] = field(default_factory=tuple)
    mcp_url: str | None = None
    open_in: str | None = None          # builtin: where in the web app it lives
    phase: str | None = None            # planned: which roadmap step
    discover: bool = False              # connect: its tools are listed from the app itself once connected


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
    Connector("assistants", "Claude Code, Cursor, VS Code", "ai", "builtin",
              "Use your library from other AI assistants: they search, cite and fact-check against it.",
              "DocuMind's MCP server, with a key you create here", "Your library, read-only"),
    Connector("telegram", "Telegram", "chat", "builtin",
              "Ask your library from your phone: type or send a voice note, or send a file to add it.",
              "DocuMind's Telegram bot, linked to this library with a one-time code",
              "Only what you send the bot. DocuMind keeps the chat's id, never your number"),
    Connector("calendar", "Google Calendar", "work", "connect",
              "Add deadlines and meetings from your documents as events after you approve, and answer questions about them.",
              "Google's Calendar API through DocuMind's Google app, with access to events only.",
              "Events on your main Google calendar",
              (Tool("events", "Read your events", "read", "on", "When your documents don't answer, look in your calendar and cite the event"),
               Tool("create", "Add events", "act", "ask", "Add a deadline or meeting to your calendar, after you approve the preview"))),
    Connector("linear", "Linear", "work", "connect", "Find issues and projects, and turn action items into issues after you approve.",
              "Linear's official MCP server. DocuMind registers itself while you sign in, so there's no key to create.",
              "The workspaces you can open in Linear", mcp_url="https://mcp.linear.app/mcp", discover=True),
    Connector("atlassian", "Jira and Confluence", "work", "connect",
              "Search Jira and Confluence, and create Jira tasks from action items after you approve.",
              "Atlassian's official MCP server. DocuMind registers itself while you sign in, so there's no key to create.",
              "The Atlassian sites you approve while signing in", mcp_url="https://mcp.atlassian.com/v1/mcp", discover=True),
    Connector("github", "GitHub", "code", "connect",
              "Find issues, pull requests and docs in your repositories, and open an issue from an action item or an answer after you approve.",
              "GitHub's API through DocuMind's GitHub app. GitHub asks for repository access, which covers private repositories.",
              "Repositories you own or take part in",
              (Tool("search", "Search issues and pull requests", "read", "on", "When your documents don't answer, look in your repositories' issues and pull requests and cite them"),
               Tool("docs", "Read docs in your repositories", "read", "on", "Look in Markdown files (READMEs, docs) in your own repositories"),
               Tool("issue", "Open issues", "act", "ask", "Open an issue from an action item or an answer, after you approve the preview"))),
    Connector("claude", "Claude", "ai", "planned", "Ask your library from inside Claude, with the same citations.",
              "A connector you add in Claude and approve here, with no key to copy", "Your library, read-only", phase="Next"),
    Connector("chatgpt", "ChatGPT", "ai", "planned", "Ask your library from inside ChatGPT, with the same citations.",
              "A connector you add in ChatGPT and approve here, with no key to copy", "Your library, read-only", phase="Next"),
    Connector("slack", "Slack", "work", "planned", "Share an answer with its citations to a channel.",
              "Slack's official MCP server with a DocuMind Slack app", "Channels you pick", phase="Later"),
    Connector("gmail", "Gmail", "work", "builtin", "Check the email you're reading against your documents, or add it to your library.",
              "Inside Gmail through the DocuMind extension's bubble (no Gmail sign-in or mail access is kept)",
              "The open email, only when you click"),
    Connector("docs", "Google Docs", "notes", "builtin", "Fact-check the draft you're writing against your sources, or add the doc to your library.",
              "Inside Google Docs through the DocuMind extension's bubble", "The open document, only when you click"),
)

BY_ID = {c.id: c for c in CATALOG}
MODES = {"read": ("on", "off"), "import": ("on", "off"), "act": ("ask", "off")}


def tool(connector: str, tool_id: str) -> Tool | None:
    c = BY_ID.get(connector)
    return next((t for t in c.tools if t.id == tool_id), None) if c else None


def tool_kind(info: dict) -> str:
    """A discovered tool's kind from the app's own label: read-only tools read, everything else acts."""
    return "read" if info.get("read_only") else "act"


def discovered(owner: str, connector: str, fresh: bool = False) -> list[dict]:
    """A discover connector's tools, live from the app, each with this owner's rule."""
    from services.connectors import mcp_client, store

    c = BY_ID[connector]
    found = mcp_client.tools(owner, connector, c.mcp_url, fresh=fresh)
    stored = store.rules(owner, connector)
    out = []
    for name, info in sorted(found.items(), key=lambda kv: (tool_kind(kv[1]) != "read", kv[0])):
        kind = tool_kind(info)
        mode = stored.get(name) if stored.get(name) in MODES[kind] else ("on" if kind == "read" else "ask")
        out.append({"id": name, "label": info.get("title") or name, "detail": info.get("description", ""), "kind": kind,
                    "default": "on" if kind == "read" else "ask", "modes": list(MODES[kind]), "mode": mode})
    return out


def rules(owner: str | None, connector: str) -> dict[str, str]:
    """Each tool's rule for this owner: the stored choice if valid, else the default."""
    from services.connectors import store

    c = BY_ID[connector]
    stored = store.rules(owner, connector) if owner else {}
    if c.discover:
        return dict(stored)
    return {t.id: stored[t.id] if stored.get(t.id) in MODES[t.kind] else t.default for t in c.tools}


def mode(owner: str | None, connector: str, tool_id: str) -> str:
    return rules(owner, connector).get(tool_id, "off")


def describe(c: Connector) -> dict:
    d = asdict(c)
    d["tools"] = [{**asdict(t), "modes": list(MODES[t.kind])} for t in c.tools]
    d.pop("mcp_url", None)
    return d
