# documind-sdk

Ask your DocuMind library from Python. You get the same cited answers, checks and refusals as in the web app.

```bash
pip install "git+https://github.com/cs-gitrp/documind-backend#subdirectory=sdk/python"
```

```python
from documind_sdk import DocuMind

dm = DocuMind(api_key="dvl_...")          # Settings → Connect an AI assistant → "Or with a key"

doc = dm.upload("lease.pdf")              # waits until it's indexed
a = dm.ask("When can the tenant end the lease?", document_id=doc["id"])
print(a.text)                             # with [n] citations
print(a.sources[0]["page"], a.sources[0]["text"][:120])

table = dm.extract_table("extract the vendor, amount and due date from these invoices")
open("invoices.csv", "w").write(table.csv)        # empty cells: the document doesn't say

report = dm.research("how do these policies treat remote work?")
print(report.markdown)                    # sections, key findings, disagreements, numbered sources

dm.redacted(doc["id"], "lease (redacted).pdf")    # personal data removed, not just hidden
```

## Keys

- The key is a device key from your library. It acts as your library and nothing else.
- You can revoke it any time in Settings.
- Every call goes to the DocuMind API (`base_url`), which also serves interactive docs at `/docs`.

## Assistants

To use DocuMind from Claude, ChatGPT, Cursor or VS Code instead, add `https://<api>/mcp` as a connector. The same abilities are tools there: `ask`, `search_documents`, `extract_table`, `research`, `get_brief`, `get_actions`, `map_document` and `verify_answer`.
