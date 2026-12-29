# ADR 0002: The backend stays on its ZeroGPU Space; the old Docker Space is for lighter backends

- Status: accepted, 29 Dec 2026
- Context: free hosting with no card, until at least mid-2028

## The problem

DocuMind's backend is an ordinary FastAPI app with its own `Dockerfile`. It must run free, with no card on file, for a long
time, and must not crawl or fall over in front of a visitor. Hugging Face no longer offers new free CPU or Docker Spaces. Two
kinds of Space are left to us: the ZeroGPU Space DocuMind already runs on, and one older free Docker Space (2 CPUs, 16 GB),
which Distill uses.

DocuMind uses no GPU. Embeddings, reranking, OCR, names and dates, and speech all run on ONNX Runtime on the CPU. A ZeroGPU
Space only starts with at least one GPU function wired to the page, so `app.py` declares one that is never called. It costs
no GPU quota.

## What we measured (29 Dec 2026, the same jobs on both Spaces, one at a time)

| Job | Docker Space, 2 CPUs | ZeroGPU Space, 16 CPUs allowed |
| --- | --- | --- |
| Open the documents list | 0.75 s | 0.77 s |
| First words of an answer | 2.4-4.5 s | 1.9-2.7 s |
| Search four documents | 0.25 s; 5 people at once 0.8 s | 0.09 s; 5 people 0.2 s |
| Read a 32-page PDF | 9.7 s | 4.6 s |
| Read a 10-page scan | 111 s | 40 s |
| Find names and dates, 32 pages | 92 s | 19 s |

Both stayed up under load: a 50-page scan while five people asked and searched gave no failures and no restarts on the Docker
Space, with a peak of 4.1 GB of memory. Speed is what separates them. DocuMind's heavy work is bound by the CPU, and the ZeroGPU
Space allows it eight times as many cores.

## Decision

The backend stays on its ZeroGPU Space. The Space is a host for the same FastAPI app: `app.py` mounts a small status page and
the placeholder GPU function around `main:app`, and nothing else in the code knows where it runs.

The Docker Space hosts backends that are light on the CPU (Distill now, more later), behind one router. Each runs as its own
program with its own packages, keys, memory limit and restarts (`deploy/shared-space/`, tested end to end in CI). DocuMind is
part of that image as well, so moving it is one upload, should the ZeroGPU Space stop working for it.

## Consequences

- A visitor gets the faster host for scans, names and dates, and voices.
- The placeholder GPU function has to stay as long as the backend lives on ZeroGPU.
- Leaving costs little: the backend address is one setting on the website, and the data lives in a private dataset, not on the
  Space. A sleeping Space takes a minute or two to wake for its first visitor.
- Not chosen: AWS Lambda (CPU and request-size limits, and its free plan needs a paid upgrade to last), Render and Railway (too
  little CPU or memory for the models), Google Cloud and Modal (payment up front or a card on file).
