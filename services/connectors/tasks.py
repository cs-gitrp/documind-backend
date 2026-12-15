"""
Action items (D1) into work apps: a Linear issue or a Jira task, created only from the person's Approve on a preview.

Each app's real tools are used (read from the live server on 7 Dec 2026):
  * Linear: list_teams, then save_issue {title, description, team, dueDate}.
  * Jira: getAccessibleAtlassianResources (sites), getVisibleJiraProjects {cloudId, action: "create"}, then
    createJiraIssue {cloudId, projectKey, issueTypeName, summary, description, contentFormat: "markdown"}, with the
    due date in additional_fields.duedate.
Results are read defensively (JSON or text); the issue's link is returned when the app gives one.
"""

from __future__ import annotations

import json
import re

from services.connectors import BY_ID, mcp_client

LINEAR_CREATE, JIRA_CREATE = "save_issue", "createJiraIssue"


def _call(owner: str, cid: str, tool: str, args: dict) -> dict:
    res = mcp_client.call(owner, cid, BY_ID[cid].mcp_url, tool, args)
    if res["error"]:
        raise mcp_client.ConnectorError(f"{BY_ID[cid].name} refused: {res['text'][:200] or 'try again'}")
    return res


def _data(res: dict):
    if res["data"] is not None:
        return res["data"]
    try:
        return json.loads(res["text"])
    except ValueError:
        return None


# ── Linear ─────────────────────────────────────────────

def linear_teams(owner: str) -> list[dict]:
    d = _data(_call(owner, "linear", "list_teams", {"limit": 50}))
    teams = d.get("teams", []) if isinstance(d, dict) else d if isinstance(d, list) else []
    return [{"id": t.get("id"), "name": t.get("displayName") or t.get("name") or t.get("key"), "key": t.get("key")}
            for t in teams if isinstance(t, dict) and t.get("id")]


def linear_create(owner: str, title: str, description: str, team: str, due: str | None) -> dict:
    args = {"title": title, "description": description, "team": team}
    if due:
        args["dueDate"] = due
    res = _call(owner, "linear", LINEAR_CREATE, args)
    d = _data(res)
    issue = (d.get("issue") if isinstance(d, dict) and isinstance(d.get("issue"), dict) else d) if isinstance(d, dict) else {}
    url = issue.get("url") if isinstance(issue, dict) else None
    key = issue.get("identifier") if isinstance(issue, dict) else None
    if not url:
        m = re.search(r"https://linear\.app/\S+?/issue/[A-Z0-9]+-\d+\S*", res["text"])
        url = m.group(0).rstrip('",)') if m else None
    if not key:
        m = re.search(r"\b[A-Z][A-Z0-9]{1,9}-\d+\b", res["text"])
        key = m.group(0) if m else None
    return {"url": url, "key": key}


# ── Jira ───────────────────────────────────────────────

def jira_sites(owner: str) -> list[dict]:
    d = _data(_call(owner, "atlassian", "getAccessibleAtlassianResources", {}))
    sites = d if isinstance(d, list) else (d.get("resources") or d.get("sites") or []) if isinstance(d, dict) else []
    return [{"id": s.get("id"), "name": s.get("name"), "url": s.get("url")} for s in sites
            if isinstance(s, dict) and s.get("id") and "write:jira-work" in (s.get("scopes") or ["write:jira-work"])]


def jira_projects(owner: str, site: str) -> list[dict]:
    d = _data(_call(owner, "atlassian", "getVisibleJiraProjects", {"cloudId": site, "action": "create", "maxResults": 50}))
    if isinstance(d, dict):
        projects = d.get("values") or d.get("projects") or []
    else:
        projects = d if isinstance(d, list) else []
    return [{"key": p.get("key"), "name": p.get("name") or p.get("key")} for p in projects if isinstance(p, dict) and p.get("key")]


def jira_create(owner: str, title: str, description: str, site: str, project: str, due: str | None) -> dict:
    args = {"cloudId": site, "projectKey": project, "issueTypeName": "Task", "summary": title,
            "description": description, "contentFormat": "markdown"}
    if due:
        args["additional_fields"] = {"duedate": due}
    res = _call(owner, "atlassian", JIRA_CREATE, args)
    d = _data(res)
    key = d.get("key") if isinstance(d, dict) else None
    if not key:
        m = re.search(rf"\b{re.escape(project)}-\d+\b", res["text"])
        key = m.group(0) if m else None
    base = next((s["url"] for s in jira_sites(owner) if s["id"] == site), None) if key else None
    return {"url": f"{base}/browse/{key}" if base and key else None, "key": key}
