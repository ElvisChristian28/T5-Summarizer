import React, { useState } from "react";

function App() {
  const [dialogue, setDialogue] = useState("");
  const [summary, setSummary] = useState("");
  const [loading, setLoading] = useState(false);

  function capitalizeFirstLetter(str) {
  if (!str) return ""; // Handle empty strings safely
  return str.charAt(0).toUpperCase() + str.slice(1);
  }

  const handleSubmit = async (e) => {
    e.preventDefault();

    const cleanedDialogue = dialogue.trim();

    if (!cleanedDialogue) {
      return;
    }

    setSummary("Processing...");
    setLoading(true);

    try {
      const res = await fetch("http://127.0.0.1:8000/summarize", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          dialogue: cleanedDialogue,
        }),
      });

      if (!res.ok) {
        throw new Error(`Server Error: ${res.status}`);
      }

      const data = await res.json();
      setSummary(capitalizeFirstLetter(data) || "No summary returned");
    } catch (err) {
      setSummary(`Error: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <h1>Text Summarizer</h1>

      <h3>Using Text Summarizer</h3>

      <p>
        Write or paste your content for quick summarization.
      </p>

      <form onSubmit={handleSubmit}>
        <textarea
          id="text-input"
          value={dialogue}
          onChange={(e) => setDialogue(e.target.value)}
          placeholder="Enter your dialogue here..."
          required
        />

        <br />

        <button
          type="submit"
          className="btn btn-outline-dark"
          disabled={loading}
        >
          {loading ? "Processing..." : "Submit"}
        </button>
      </form>

      <div className="Summary-output">
        <h3>Content Summary</h3>

        <p>Your Content Summary</p>

        <p id="summary-text">
          {summary}
        </p>
      </div>
    </div>
  );
}

export default App;