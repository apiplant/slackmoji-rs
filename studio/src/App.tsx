import { Header } from "./Header";
import { Show, createSignal, onCleanup } from "solid-js";

export function App() {
  const [prompt, setPrompt] = createSignal("");
  const [count, setCount] = createSignal(4);
  const [seed, setSeed] = createSignal(0);
  const [imageUrl, setImageUrl] = createSignal("");
  const [error, setError] = createSignal("");
  const [busy, setBusy] = createSignal(false);
  const controller = new AbortController();

  onCleanup(() => {
    controller.abort();
    if (imageUrl()) URL.revokeObjectURL(imageUrl());
  });

  async function generate(event: SubmitEvent) {
    event.preventDefault();
    const description = prompt().trim();
    if (busy() || !description) return;
    setBusy(true);
    setError("");
    try {
      const response = await fetch("/generate", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ prompt: description, count: count(), seed: seed(), steps: 16, guidance: 3, size: 128 }),
        signal: controller.signal,
      });
      if (!response.ok) throw new Error((await response.text()) || "Could not generate emoji.");
      const blob = await response.blob();
      if (controller.signal.aborted) return;
      if (imageUrl()) URL.revokeObjectURL(imageUrl());
      setImageUrl(URL.createObjectURL(blob));
    } catch (cause) {
      if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : "Could not generate emoji.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <Header name="slackmoji" repository="slackmoji-rs" />
      <main>
        <form onSubmit={generate}>
          <label for="prompt">Emoji prompt</label>
          <input id="prompt" maxlength="1000" required value={prompt()} onInput={(event) => setPrompt(event.currentTarget.value)} />
          <div class="actions">
            <label>Variations
              <select value={count()} onChange={(event) => setCount(Number(event.currentTarget.value))}>
                <option value="1">1</option><option value="2">2</option><option value="4">4</option>
                <option value="6">6</option><option value="8">8</option>
              </select>
            </label>
            <label>Seed
              <input type="number" min="0" max="4294967295" value={seed()} onInput={(event) => setSeed(Number(event.currentTarget.value) || 0)} />
            </label>
            <button type="submit" disabled={busy() || !prompt().trim()}>{busy() ? "Generating…" : "Generate emoji"}</button>
          </div>
        </form>
        <Show when={error()}><p role="alert">{error()}</p></Show>
        <Show when={imageUrl()}>
          <div class="output">
            <img class="sprites" src={imageUrl()} alt="Generated emoji variations" />
            <a href={imageUrl()} download="slackmoji-sprites.png">Download PNG</a>
          </div>
        </Show>
      </main>
    </>
  );
}
