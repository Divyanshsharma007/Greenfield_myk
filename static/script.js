// Greenfield Motors chat UI. Plain JavaScript, no frameworks.
// The browser only ever talks to OUR backend (/api/chat); the Gemini API key
// stays on the server.

const messagesEl = document.getElementById("messages");
const formEl = document.getElementById("chat-form");
const inputEl = document.getElementById("message-input");
const sendButton = document.getElementById("send-button");
const typingEl = document.getElementById("typing");
const newChatButton = document.getElementById("new-chat");

const WELCOME =
  "Hello! I'm the Greenfield Motors service assistant. I can answer questions about our " +
  "services, prices and policies, check free slots, and book your appointment. How can I help?";

// A session id keeps the conversation together across messages. It lives in
// sessionStorage, so each browser tab is a separate customer conversation.
function getSessionId() {
  let id = sessionStorage.getItem("gm_session_id");
  if (!id) {
    id = crypto.randomUUID();
    sessionStorage.setItem("gm_session_id", id);
  }
  return id;
}

function scrollToBottom() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

// textContent (not innerHTML) so nothing from the bot or user is run as HTML.
// `note` is an optional small line under the message (e.g. "answered from FAQ cache").
function addMessage(text, kind, note = null) {
  const div = document.createElement("div");
  div.className = `message ${kind}`;
  div.textContent = text;
  if (note) {
    const noteEl = document.createElement("div");
    noteEl.className = "message-note";
    noteEl.textContent = note;
    div.appendChild(noteEl);
  }
  messagesEl.appendChild(div);
  scrollToBottom();
}

function addCard(title, body, { question = null, confirmed = false } = {}) {
  const card = document.createElement("div");
  card.className = confirmed ? "card confirmed" : "card";

  const titleEl = document.createElement("div");
  titleEl.className = "card-title";
  titleEl.textContent = title;
  card.appendChild(titleEl);

  const bodyEl = document.createElement("div");
  bodyEl.textContent = body;
  card.appendChild(bodyEl);

  if (question) {
    const questionEl = document.createElement("div");
    questionEl.className = "card-question";
    questionEl.textContent = question;
    card.appendChild(questionEl);
  }
  messagesEl.appendChild(card);
  scrollToBottom();
}

function setLoading(isLoading) {
  typingEl.hidden = !isLoading;
  sendButton.disabled = isLoading;
  inputEl.disabled = isLoading;
  if (!isLoading) inputEl.focus();
  scrollToBottom();
}

function formatTime12h(hhmm) {
  const [h, m] = hhmm.split(":").map(Number);
  const suffix = h >= 12 ? "PM" : "AM";
  return `${((h + 11) % 12) + 1}:${String(m).padStart(2, "0")} ${suffix}`;
}

function showBookingConfirmed(booking) {
  const body =
    `Reference: ${booking.reference}\n` +
    `${booking.day}, ${booking.date} at ${formatTime12h(booking.time)}\n` +
    `${booking.car_make} ${booking.car_model}: ${booking.services.join(", ")}`;
  addCard("✔ Booking confirmed", body, { confirmed: true });
}

async function sendMessage(text) {
  const response = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: getSessionId(), message: text }),
  });

  let data = null;
  try {
    data = await response.json();
  } catch {
    // fall through: non-JSON error page
  }
  if (!response.ok) {
    // FastAPI puts our friendly message in "detail" (a list for validation errors).
    const detail = data && typeof data.detail === "string" ? data.detail : null;
    throw new Error(detail || "Sorry, something went wrong. Please try again.");
  }
  return data;
}

formEl.addEventListener("submit", async (event) => {
  event.preventDefault(); // Enter key and the Send button both submit the form
  const text = inputEl.value.trim();
  if (!text) return;

  addMessage(text, "user");
  inputEl.value = "";
  setLoading(true);

  try {
    const data = await sendMessage(text);
    // data.cached = the server answered from its semantic FAQ cache (no AI call).
    addMessage(data.reply, "bot", data.cached ? "⚡ Instant answer from FAQ cache" : null);
    if (data.summary) {
      // Remove the first line ("Booking summary"); it becomes the card title.
      const body = data.summary.split("\n").slice(1).join("\n");
      addCard("Booking summary", body, { question: "Would you like me to confirm this appointment?" });
    }
    if (data.booking) showBookingConfirmed(data.booking);
  } catch (error) {
    const message =
      error instanceof TypeError
        ? "Can't reach the server. Please check that it is running and try again."
        : error.message;
    addMessage(message, "error");
  } finally {
    setLoading(false);
  }
});

newChatButton.addEventListener("click", () => {
  sessionStorage.removeItem("gm_session_id");
  messagesEl.innerHTML = "";
  addMessage(WELCOME, "bot");
  inputEl.focus();
});

addMessage(WELCOME, "bot");
inputEl.focus();
