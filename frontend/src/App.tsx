// Two pages, switched with the URL hash (#/chat, #/review) so links and reloads work
// without a router dependency.
import { useCallback, useEffect, useState } from "react";
import { api, API_URL } from "./api";
import { ChatPage } from "./pages/ChatPage";
import { ReviewPage } from "./pages/ReviewPage";

type Page = "chat" | "review";
const pageFromHash = (): Page => (window.location.hash === "#/review" ? "review" : "chat");

export function App() {
  const [page, setPage] = useState<Page>(pageFromHash);
  const [pending, setPending] = useState(0);
  const [model, setModel] = useState<string | null>(null);

  useEffect(() => {
    const onHash = () => setPage(pageFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  // Keep the review badge up to date on every page.
  useEffect(() => {
    const poll = () =>
      api
        .health()
        .then((h) => {
          setPending(h.pending_reviews);
          setModel(h.llm_model);
        })
        .catch(() => setModel(null));
    poll();
    const t = setInterval(poll, 5000);
    return () => clearInterval(t);
  }, []);

  const onCount = useCallback((n: number) => setPending(n), []);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo">X</span>
          <div>
            <b>Bank X</b> Support Agent
            <div className="small muted">demo · synthetic data</div>
          </div>
        </div>
        <nav>
          <a href="#/chat" className={page === "chat" ? "active" : ""}>Chat</a>
          <a href="#/review" className={page === "review" ? "active" : ""}>
            Review queue {pending > 0 && <span className="count">{pending}</span>}
          </a>
        </nav>
        <div className="small muted api-status">
          <span className={`dot ${model ? "dot-ok" : "dot-bad"}`} />
          {model ? `API ok · ${model}` : `API offline (${API_URL})`}
        </div>
      </header>
      {/* Both pages stay mounted, so the chat keeps its history while you review. */}
      <main>
        <div hidden={page !== "chat"}><ChatPage /></div>
        <div hidden={page !== "review"}><ReviewPage onCountChange={onCount} /></div>
      </main>
    </div>
  );
}
