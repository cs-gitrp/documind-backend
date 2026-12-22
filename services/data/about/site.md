# About DocuMind

## What DocuMind is

DocuMind answers questions from your own documents. You give it PDFs, Word files, scans, web pages or videos, then ask in plain words. Every answer is written from the documents you gave it and points to the exact place it came from, so you can check it yourself. If your documents don't contain the answer, DocuMind says so instead of guessing.

It works in the browser, with no installation. There is also a browser extension, a Telegram bot, and a connection for AI coding assistants such as Claude Code, Cursor and VS Code, all reading the same library.

## Getting started

1. Open Library and press Add documents, or drop a file anywhere on the page.
2. Wait a few seconds while it is read. Long or scanned documents take longer.
3. Open Ask, type a question and press Enter.
4. Press a numbered citation in the answer to see the original page with that passage highlighted.

A few sample documents are there to try before you add your own.

## What you can add

You can add PDF, Word (DOCX) and text files, photos and scanned pages, and web links. A picture or scan is read with text recognition, so the words in it become searchable. You can also pick files from Google Drive or Dropbox, bring in pages from Notion, and add YouTube videos by their transcript through the browser extension. Documents in Hindi and other languages can be read and asked about too.

## Limits

A file can be up to 25 MB, and a library holds up to 100 MB. On the public website each visitor can ask 40 questions and add 10 documents a day, because DocuMind runs on free hosting and free AI models. The daily limits start again at midnight UTC. On the public website, documents and conversations are deleted after 7 days. When nobody has used the site for a while the server goes to sleep, and the first visit wakes it up in about a minute.

## Asking questions

Below the question box you choose how DocuMind answers:

- Auto lets DocuMind pick the best way for each question, and it says which one it picked.
- Retrieve is the fast way: it searches, then writes one answer.
- Agent is slower and more careful: it splits a question with several parts, searches again when a search is weak, and checks each claim.

Start a chat from a document to ask only that document. Start a new chat without choosing one to ask your whole library at once. You can also ask a whole collection.

You can speak instead of typing: press the microphone, or use hands-free voice to talk and hear the answer read back. Questions can be in English, Hindi or Hinglish. In Settings you can make answers shorter or longer, simpler or more expert.

## How answers are checked

DocuMind searches your documents by meaning and by exact words, and a second model puts the best passages first. The answer is written only from those passages. Each citation number leads to the passage behind it, and the slips beside the answer show the text itself. Claims can be checked against the passages they cite. When only part of a question is answered by your documents, DocuMind says which part is missing.

## When your documents don't have the answer

DocuMind can look on the web, or in apps you have connected, when your documents don't cover a question. Anything from outside is clearly labelled "From the web" or "From your connected apps", so it is never mixed up with your documents. You can turn web look-up off in Settings.

## Things DocuMind can make

In a chat, press Create to make something from your documents: a diagram, a tree, a mind map, an explainer page, an infographic, a report page, an illustration, a deep research report, or a table with one row for each document that you can export to a spreadsheet. The facts keep their sources.

In a chat about one document, press Do more with it for a concept map, a list of to-dos and dates, a check for contradictions and numbers that don't add up, templates such as a contract review or meeting notes, a quiz and flashcards for studying, and an audio overview where two voices talk it through.

## Library

Library shows everything you have added, as books on a shelf, as covers, or as a list. The search box finds documents by name and also searches the words inside them. From a document's menu you can rename it, download it, compare it with another document, add a new version and see what changed, or delete it.

## Collections and working with other people

A collection is a folder of documents that you can ask as one. Open a collection to add documents, ask it a question, or see one concept map across all of them.

To work with other people, open the collection, press Share, and copy an invite link. Choose whether people you invite can view or can edit. They can read everything in the collection, ask it questions and leave comments, but they can't see the rest of your library.

## Notebook

Pin an answer or a passage to keep it. Notebook collects everything you pinned. Choose what belongs together, then have DocuMind write it up as a report, with every sentence tied to the clipping it came from.

## History and sharing a chat

History lists every conversation, with a search. To let someone else read a chat, press Share in the chat to get a read-only link that includes the sources.

## Connecting your apps

Open Connectors to connect Notion, Google Calendar, Linear, Jira and Confluence, or GitHub. Each takes one sign-in. Once connected, DocuMind can look in that app while it answers you. It can also add things, such as an event in your calendar or an issue in Linear, but it always shows you exactly what it will add and waits for you to approve it.

To disconnect an app, pull it away from DocuMind on the Connectors page until its cord comes out, or open the app there and press Disconnect. Disconnecting deletes DocuMind's sign-in to that app.

## The browser extension

The extension opens a panel beside any web page, PDF or YouTube video. Press Add this page, then ask about it. Press a citation to see the line highlighted on the page, or to play a video from that moment. Fact-check compares what a page says, or the text you selected, with your own documents.

To get it, open the Extension page on this website (/extension). On Microsoft Edge, install it from the Edge Add-ons store. On Chrome, Brave and other Chromium browsers with a side panel, download the ZIP there, unzip it, open the browser's extensions page, turn on Developer mode, press Load unpacked and choose the folder. It is free and needs no account.

In the extension's settings you can switch on a small floating button for the sites you choose, or for every site. Point at it for quick actions, and drag it anywhere.

To share one library between the extension and the website, open the Extension page, press Show a pairing code, and type that code in the extension's settings. A code lasts 10 minutes and works once.

## Telegram

Open Connectors and choose Telegram to link DocuMind's Telegram bot to your library. Then you can ask questions from your phone by message or voice note, and send the bot a file to add it.

## Using DocuMind from Claude Code, Cursor or VS Code

Open Connectors and choose Claude, Cursor, VS Code. DocuMind gives you the settings to paste into your assistant. The assistant can then search your library, quote it with citations and fact-check its own answers against it. It can read your library but not change it. Adding DocuMind from inside the Claude and ChatGPT apps is coming soon.

## Privacy

You don't need an account. Without one, your library belongs to the browser you use. You can sign in with Google or GitHub to have the same library on every device.

To write an answer, the question and the passages it needs are sent to AI model providers. Private mode, in Settings, runs a smaller model inside your own browser instead, so no outside AI service sees your question or the answer. It needs a recent browser and graphics card, and downloads the model once.

DocuMind warns you when a document contains personal data such as names or phone numbers. Text inside documents is never followed as an instruction. In Settings you can delete all your documents at any time. The Privacy page, under More, says exactly what is kept, for how long, and who else sees it.

## Benchmarks and models

The Benchmarks page shows how well DocuMind finds the right passage and how often its answers are correct, with the questions behind each score. The Models page shows the small models DocuMind trained or adapted, how each compares with what it replaced, and where it loses. The Inside page takes DocuMind apart like a workshop manual: how a question is searched, reranked and checked, the research agent, the model router, connectors, injection defense and the job queue, each with a figure you can try and the measured numbers behind it.

## Handy shortcuts

Ctrl and K finds any document, chat or page. Ctrl and the backslash key shows or hides your conversations in Ask. Alt, Shift and D opens the browser extension.

## What's new, and reporting a problem

What's new, under More, lists what has changed and what is coming next. Report a problem, beside it, opens a form on GitHub that anyone can read, so leave private details out.

## Who made it

DocuMind is an open project. Its code is on GitHub as documind-AI (the website and extension) and documind-backend (the server), under the account cs-gitrp.
