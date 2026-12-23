# Secure Score React Frontend

React + Vite frontend for the FastAPI backend in the parent directory.

## Run locally

From this directory:

```powershell
npm install
npm run dev
```

Open http://127.0.0.1:5173. During development, Vite proxies `/api` requests
to the backend at http://127.0.0.1:8000, so no CORS configuration is needed.
Start the backend and its separate MCP server as usual.

## Backend endpoints used

- `GET /` - checks whether the backend is reachable.
- `POST /ask` - sends `{ "question": "..." }` and displays `answer`, `ttft`,
  `judge_score`, and `judge_reasoning`.

To use a different backend URL, copy `.env.example` to `.env.local`, set
`VITE_API_BASE_URL`, and configure CORS on the backend for the frontend origin.
