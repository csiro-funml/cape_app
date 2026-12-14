import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { workspaceRoute } from "./workspace.js";

// Keep visited workspaces mounted so File objects and unfinished reviews stay in memory.
export default function useWorkspaceNavigation() {
  const [route, setRoute] = useState(() => workspaceRoute(window.location.href));
  const [visited, setVisited] = useState(() => new Set([route.view]));
  const current = useRef(route);
  const scrollPositions = useRef(new Map());

  useEffect(() => {
    const previousRestoration = window.history.scrollRestoration;
    window.history.scrollRestoration = "manual";
    function move(next, push) {
      scrollPositions.current.set(current.current.view, window.scrollY);
      if (push) window.history.pushState(null, "", next.href);
      current.current = next;
      setVisited((views) => new Set([...views, next.view]));
      setRoute({ ...next, navigation: push ? "link" : "history" });
    }
    function click(event) {
      if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      const link = event.target.closest("a[href]");
      if (!link || link.hasAttribute("download") || (link.target && link.target !== "_self")) return;
      const url = new URL(link.href, window.location.href);
      const next = workspaceRoute(url.href);
      if (url.origin !== window.location.origin || !["/setup", "/expert", "/admin", "/"].includes(next.path)) return;
      event.preventDefault();
      move(next, true);
    }
    const pop = () => move(workspaceRoute(window.location.href), false);
    document.addEventListener("click", click);
    window.addEventListener("popstate", pop);
    return () => {
      document.removeEventListener("click", click);
      window.removeEventListener("popstate", pop);
      window.history.scrollRestoration = previousRestoration;
    };
  }, []);

  useLayoutEffect(() => {
    window.scrollTo(0, scrollPositions.current.get(route.view) || 0);
  }, [route]);
  return { route, visited };
}
