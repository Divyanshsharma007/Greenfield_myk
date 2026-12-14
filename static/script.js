// Greenfield Motors chat UI. Plain JavaScript, no frameworks.
// The browser only ever talks to OUR backend (/api/chat); the Gemini API key
// stays on the server.
//
// Security note: every piece of text from the customer or the bot is inserted
// with textContent (never innerHTML), so nothing in a message can run as HTML.
// The only innerHTML used is for the fixed SVG icons defined in this file.
//
// Conversation history is kept ONLY in this browser (localStorage). Each saved
// conversation remembers its session_id, so reopening it continues the same
// conversation on the server (as long as the server still has it in memory).

const messagesEl = document.getElementById("messages");
const formEl = document.getElementById("chat-form");
const inputEl = document.getElementById("message-input");
const sendButton = document.getElementById("send-button");
const typingEl = document.getElementById("typing");
const newChatButton = document.getElementById("new-chat");
const newChatSideButton = document.getElementById("new-chat-side");
const historyPanel = document.getElementById("history-panel");
const historyList = document.getElementById("history-list");
const historyEmpty = document.getElementById("history-empty");
const clearHistoryButton = document.getElementById("clear-history");
const openHistoryButton = document.getElementById("open-history");
const closeHistoryButton = document.getElementById("close-history");
const backdropEl = document.getElementById("backdrop");
const themeToggle = document.getElementById("theme-toggle");

const WELCOME =
  "Hello! 👋 I'm the Greenfield Motors service assistant.\n" +
  "I can answer questions about our services, prices and policies, check free slots, " +
  "and book your appointment. How can I help you today?";

// Quick replies shown under the welcome message of a new conversation.
const QUICK_REPLIES = [
  "What are your opening hours?",
  "Show service prices",
  "What's the earliest slot available?",
  "I'd like to book a service",
];

// The confirm button sends this text; the server's guard accepts it as a clear "yes".
const CONFIRM_TEXT = "Yes, please confirm the booking";

const HISTORY_KEY = "gm_conversations";   // localStorage: saved conversations
const SESSION_KEY = "gm_session_id";      // sessionStorage: the open conversation in this tab
const THEME_KEY = "gm_theme";             // localStorage: "light" | "dark"
const MAX_CONVERSATIONS = 20;             // oldest are dropped beyond this
const MAX_EVENTS = 200;                   // per conversation

// Fixed icons (static strings, never built from user data).
const ICONS = {
  clipboard: '<svg viewBox="0 0 24 24"><rect x="5" y="4" width="14" height="17" rx="2"/><path d="M9 4h6v3H9zM8.5 11h7M8.5 15h5"/></svg>',
  check: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="m8 12.5 2.8 2.8L16 10"/></svg>',
  bolt: '<svg viewBox="0 0 24 24"><path d="M13 3 5 14h6l-1 7 8-11h-6l1-7Z"/></svg>',
  chat: '<svg viewBox="0 0 24 24"><path d="M5 5h14a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H10l-4 3v-3H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1Z"/></svg>',
  calendar: '<svg viewBox="0 0 24 24"><rect x="3.5" y="5" width="17" height="15" rx="2"/><path d="M3.5 10h17M8 3v4M16 3v4"/></svg>',
  shield: '<svg viewBox="0 0 24 24"><path d="M12 3 5 6v5c0 4.5 3 8.3 7 10 4-1.7 7-5.5 7-10V6l-7-3Z"/></svg>',
  trash: '<svg viewBox="0 0 24 24"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/></svg>',
};

let busy = false;          // true while waiting for the server
let activeControls = [];   // quick-reply / card buttons that stop working once the chat moves on
let current = null;        // the open conversation: { id, events: [...] }

// ================================================================ day / night theme

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  const toNight = theme !== "dark";
  themeToggle.setAttribute("aria-label", toNight ? "Switch to night mode" : "Switch to day mode");
  themeToggle.title = toNight ? "Night mode" : "Day mode";
  document.querySelector('meta[name="theme-color"]').content = toNight ? "#14532d" : "#0b100d";
}

themeToggle.addEventListener("click", () => {
  const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
  localStorage.setItem(THEME_KEY, next);
  applyTheme(next);
});

// ================================================================ history storage

function loadHistory() {
  try {
    const list = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    return Array.isArray(list) ? list : [];
  } catch {
    return [];   // corrupted data: start clean
  }
}

function saveHistory(list) {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(list.slice(0, MAX_CONVERSATIONS)));
  } catch {
    // storage full or blocked (private mode): the chat still works, history just isn't saved
  }
}

function findConversation(id) {
  return loadHistory().find((c) => c.id === id) || null;
}

// Add one event to the open conversation and save it (newest conversation first).
// Event types: user | bot | summary | booking.
function record(event) {
  event.time = new Date().toISOString();
  current.events.push(event);
  current.events = current.events.slice(-MAX_EVENTS);

  const firstUser = current.events.find((e) => e.type === "user");
  const entry = {
    id: current.id,
    title: firstUser ? firstUser.text.slice(0, 80) : "New conversation",
    updatedAt: event.time,
    booked: current.events.some((e) => e.type === "booking"),
    events: current.events,
  };
  const others = loadHistory().filter((c) => c.id !== current.id);
  saveHistory([entry, ...others]);
  renderHistory();
}

// ================================================================ dates

function formatClock(iso) {
  return new Date(iso).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
}

function dayLabel(iso) {
  const date = new Date(iso);
  const today = new Date();
  const yesterday = new Date();
  yesterday.setDate(today.getDate() - 1);
  if (date.toDateString() === today.toDateString()) return "Today";
  if (date.toDateString() === yesterday.toDateString()) return "Yesterday";
  return date.toLocaleDateString([], { day: "numeric", month: "short", year: "numeric" });
}

function relativeTime(iso) {
  const minutes = Math.round((Date.now() - new Date(iso).getTime()) / 60000);
  if (minutes < 1) return "Just now";
  if (minutes < 60) return `${minutes} min ago`;
  const label = dayLabel(iso);
  return label === "Today" ? formatClock(iso) : label;
}

// ================================================================ history panel

function renderHistory() {
  const list = loadHistory();
  historyList.innerHTML = "";
  historyEmpty.hidden = list.length > 0;
  clearHistoryButton.hidden = list.length === 0;

  list.forEach((conversation) => {
    const item = el("li", "history-item");
    if (current && conversation.id === current.id) item.classList.add("active");
    item.tabIndex = 0;
    item.setAttribute("role", "button");
    item.setAttribute("aria-label", `Open conversation: ${conversation.title}`);

    const icon = el("span", "history-icon");
    icon.innerHTML = conversation.booked ? ICONS.calendar : ICONS.chat;   // static icons
    item.appendChild(icon);

    const textBox = el("span", "history-text");
    textBox.appendChild(el("span", "history-title", conversation.title));
    const sub = el("span", "history-sub", relativeTime(conversation.updatedAt));
    if (conversation.booked) sub.appendChild(el("span", "history-tag", "Booked"));
    textBox.appendChild(sub);
    item.appendChild(textBox);

    const del = el("button", "history-delete");
    del.type = "button";
    del.title = "Delete conversation";
    del.setAttribute("aria-label", "Delete conversation");
    del.innerHTML = ICONS.trash;                                            // static icon
    del.addEventListener("click", (event) => {
      event.stopPropagation();   // don't also open it
      deleteConversation(conversation.id);
    });
    item.appendChild(del);

    item.addEventListener("click", () => openConversation(conversation.id));
    item.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        openConversation(conversation.id);
      }
    });
    historyList.appendChild(item);
  });
}

function deleteConversation(id) {
  if (busy) return;
  saveHistory(loadHistory().filter((c) => c.id !== id));
  if (current && current.id === id) startNewConversation();
  else renderHistory();
}

clearHistoryButton.addEventListener("click", () => {
  if (busy) return;
  if (!confirm("Delete all saved conversations from this browser?")) return;
  saveHistory([]);
  startNewConversation();
});

// Small screens: the history panel is a slide-in drawer.
function setDrawer(open) {
  historyPanel.classList.toggle("open", open);
  backdropEl.hidden = !open;
}
openHistoryButton.addEventListener("click", () => setDrawer(true));
closeHistoryButton.addEventListener("click", () => setDrawer(false));
backdropEl.addEventListener("click", () => setDrawer(false));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") setDrawer(false);
});

// ================================================================ rendering helpers

function scrollToBottom() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

// One message row: [avatar] [stack: bubble / extras / time]. Returns the stack
// so callers can add cards, chips or buttons under the bubble.
// restored=true: drawn from saved history (no entrance animation).
function addRow(kind, restored) {
  const row = el("div", `row ${kind}`);
  if (restored) row.classList.add("restored");
  if (kind !== "user") row.appendChild(el("span", "avatar", "GM"));
  const stack = el("div", "stack");
  row.appendChild(stack);
  messagesEl.appendChild(row);
  return stack;
}

// What the server's guardrails did (data.guardrail), as a short label for the customer.
function guardrailLabel(guardrail) {
  if (!guardrail) return null;
  if (guardrail.startsWith("input:")) return "Safety filter";
  if (guardrail.includes("output:pii")) return "Private details removed";
  if (guardrail.includes("output:grounding")) return "Answer not verified";
  return "Safety check";
}

// badge: "Instant answer" (FAQ cache); shield: a guardrail label.
function addMeta(stack, time, badge = null, shield = null) {
  const meta = el("div", "meta", formatClock(time));
  if (badge) {
    const b = el("span", "badge");
    b.innerHTML = ICONS.bolt;             // static icon
    b.appendChild(document.createTextNode(badge));
    meta.appendChild(b);
  }
  if (shield) {
    const g = el("span", "badge badge-guard");
    g.innerHTML = ICONS.shield;           // static icon
    g.appendChild(document.createTextNode(shield));
    meta.appendChild(g);
  }
  stack.appendChild(meta);
}

// kind: "user" | "bot" | "error"
function addMessage(text, kind, { badge = null, shield = null, time = new Date().toISOString(), restored = false } = {}) {
  const stack = addRow(kind, restored);
  stack.appendChild(el("div", "bubble", text));
  addMeta(stack, time, badge, shield);
  scrollToBottom();
  return stack;
}

// Buttons that send a message when clicked (quick replies, card actions).
function makeSendButton(label, text, className) {
  const button = el("button", className, label);
  button.type = "button";
  button.addEventListener("click", () => submitText(text));
  activeControls.push(button);
  return button;
}

// Old quick replies / card buttons are disabled once a new message is sent,
// so "Confirm" on an outdated summary can't be clicked later.
function retireControls() {
  activeControls.forEach((b) => (b.disabled = true));
  activeControls = [];
}

function addQuickReplies(stack, replies) {
  const chips = el("div", "chips");
  replies.forEach((text) => chips.appendChild(makeSendButton(text, text, "prompt-chip")));
  stack.insertBefore(chips, stack.lastChild);   // between the bubble and the time
}

// "Label: value" lines -> a definition list (dt/dd) inside a card.
function rowsFromLines(lines) {
  const dl = el("dl", "card-rows");
  lines.forEach((line) => {
    const cut = line.indexOf(": ");
    const row = el("div", "card-row");
    row.appendChild(el("dt", null, cut === -1 ? "" : line.slice(0, cut)));
    row.appendChild(el("dd", null, cut === -1 ? line : line.slice(cut + 2)));
    dl.appendChild(row);
  });
  return dl;
}

function cardHead(icon, title) {
  const head = el("div", "card-head");
  head.innerHTML = icon;                  // static icon
  head.appendChild(el("span", null, title));
  return head;
}

// The summary text comes from the server (validated data), not from the model.
// interactive=false: drawn from history where the chat has already moved on.
function showSummary(summary, { time = new Date().toISOString(), restored = false, interactive = true } = {}) {
  const lines = summary.split("\n").slice(1);   // first line "Booking summary" becomes the title
  const stack = addRow("bot", restored);
  const card = el("div", "card");
  card.appendChild(cardHead(ICONS.clipboard, "Please review your booking"));
  card.appendChild(rowsFromLines(lines));
  card.appendChild(el("div", "card-question", "Is everything correct?"));

  const actions = el("div", "card-actions");
  const confirmButton = makeSendButton("✓ Yes, confirm booking", CONFIRM_TEXT, "btn btn-primary");
  const change = el("button", "btn btn-ghost", "Change something");
  change.type = "button";
  change.addEventListener("click", () => {
    inputEl.value = "I'd like to change ";
    autoResize();
    inputEl.focus();
  });
  activeControls.push(change);
  if (!interactive) confirmButton.disabled = change.disabled = true;
  actions.append(confirmButton, change);
  card.appendChild(actions);

  stack.appendChild(card);
  addMeta(stack, time);
  scrollToBottom();
}

function formatTime12h(hhmm) {
  const [h, m] = hhmm.split(":").map(Number);
  const suffix = h >= 12 ? "PM" : "AM";
  return `${((h + 11) % 12) + 1}:${String(m).padStart(2, "0")} ${suffix}`;
}

function formatRupees(amount) {
  return "₹" + Number(amount).toLocaleString("en-IN");
}

function showBookingConfirmed(booking, { time = new Date().toISOString(), restored = false } = {}) {
  const stack = addRow("bot", restored);
  const card = el("div", "card confirmed");
  card.appendChild(cardHead(ICONS.check, "Booking confirmed"));

  const ref = el("div", "reference");
  ref.appendChild(el("span", null, "Booking reference"));
  ref.appendChild(el("strong", null, booking.reference));
  card.appendChild(ref);

  const lines = [
    `When: ${booking.day}, ${booking.date} at ${formatTime12h(booking.time)}`,
    `Vehicle: ${booking.car_make} ${booking.car_model}`,
    `Services: ${booking.services.join(", ")}`,
    `Estimate: ${formatRupees(booking.estimated_price)}`,
    `Name: ${booking.customer_name}`,
  ];
  if (booking.loaner_requested) lines.push("Loaner car: Requested");
  card.appendChild(rowsFromLines(lines));

  stack.appendChild(card);
  addMeta(stack, time);
  scrollToBottom();
}

// Errors are shown but not saved in the history.
function showError(message, text) {
  const stack = addMessage(message, "error");
  const retry = el("button", "retry-button", "↻ Try again");
  retry.type = "button";
  retry.addEventListener("click", () => submitText(text, { echo: false }));
  activeControls.push(retry);
  stack.insertBefore(retry, stack.lastChild);  // above the time
}

// ================================================================ conversations

function newSessionId() {
  const id = crypto.randomUUID();
  sessionStorage.setItem(SESSION_KEY, id);
  return id;
}

function resetMessages(firstTime) {
  messagesEl.innerHTML = "";
  activeControls = [];
  messagesEl.appendChild(el("div", "day-divider", dayLabel(firstTime)));
}

// A fresh conversation: new session id on the server, welcome + quick replies.
function startNewConversation() {
  if (busy) return;
  current = { id: newSessionId(), events: [] };
  const now = new Date().toISOString();
  resetMessages(now);
  const stack = addMessage(WELCOME, "bot", { time: now });
  addQuickReplies(stack, QUICK_REPLIES);
  renderHistory();
  setDrawer(false);
  inputEl.focus();
}

// Re-open a saved conversation and continue it with the same session id.
function openConversation(id) {
  if (busy) return;
  const saved = findConversation(id);
  if (!saved) return startNewConversation();

  current = { id: saved.id, events: saved.events || [] };
  sessionStorage.setItem(SESSION_KEY, saved.id);

  const firstTime = current.events.length ? current.events[0].time : new Date().toISOString();
  resetMessages(firstTime);
  addMessage(WELCOME, "bot", { time: firstTime, restored: true });

  const lastIndex = current.events.length - 1;
  current.events.forEach((event, index) => {
    const options = { time: event.time, restored: true };
    if (event.type === "user") addMessage(event.text, "user", options);
    if (event.type === "bot") addMessage(event.text, "bot", { ...options, badge: event.cached ? "Instant answer" : null,
                                                              shield: guardrailLabel(event.guardrail) });
    // Only a summary that is still the last thing in the chat can be confirmed.
    if (event.type === "summary") showSummary(event.summary, { ...options, interactive: index === lastIndex });
    if (event.type === "booking") showBookingConfirmed(event.booking, options);
  });
  messagesEl.appendChild(el("p", "restored-note",
    "Continuing a saved conversation. If the assistant was restarted since then, " +
    "it may not remember earlier details. Just repeat them."));

  renderHistory();
  setDrawer(false);
  scrollToBottom();
  inputEl.focus();
}

// ================================================================ input box

function autoResize() {
  inputEl.style.height = "auto";
  inputEl.style.height = Math.min(inputEl.scrollHeight, 140) + "px";
}

function setLoading(isLoading) {
  busy = isLoading;
  typingEl.hidden = !isLoading;
  sendButton.disabled = isLoading;
  inputEl.disabled = isLoading;
  if (!isLoading) inputEl.focus();
  scrollToBottom();
}

// ================================================================ talking to the server

async function sendMessage(text) {
  const response = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: current.id, message: text }),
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

// Send one customer message and show the answer.
// echo=false is used by "Try again": the message is already on screen and saved.
async function submitText(text, { echo = true } = {}) {
  text = text.trim();
  if (!text || busy) return;

  retireControls();
  if (echo) {
    addMessage(text, "user");
    record({ type: "user", text });
  }
  inputEl.value = "";
  autoResize();
  setLoading(true);

  try {
    const data = await sendMessage(text);
    // data.cached = the server answered from its semantic FAQ cache (no AI call).
    addMessage(data.reply, "bot", { badge: data.cached ? "Instant answer" : null, shield: guardrailLabel(data.guardrail) });
    record({ type: "bot", text: data.reply, cached: Boolean(data.cached), guardrail: data.guardrail || null });
    if (data.summary) {
      showSummary(data.summary);
      record({ type: "summary", summary: data.summary });
    }
    if (data.booking) {
      showBookingConfirmed(data.booking);
      record({ type: "booking", booking: data.booking });
    }
  } catch (error) {
    const message =
      error instanceof TypeError
        ? "Can't reach the server. Please check your connection and try again."
        : error.message;
    showError(message, text);
  } finally {
    setLoading(false);
  }
}

// ================================================================ events

formEl.addEventListener("submit", (event) => {
  event.preventDefault(); // the Send button and the Enter key both submit
  submitText(inputEl.value);
});

// Enter sends; Shift+Enter adds a new line.
inputEl.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    formEl.requestSubmit();
  }
});
inputEl.addEventListener("input", autoResize);

newChatButton.addEventListener("click", startNewConversation);
newChatSideButton.addEventListener("click", startNewConversation);

// Keep "5 min ago" labels fresh.
setInterval(renderHistory, 60000);

// ================================================================ start

applyTheme(document.documentElement.getAttribute("data-theme") || "light");
const openId = sessionStorage.getItem(SESSION_KEY);
if (openId && findConversation(openId)) openConversation(openId);   // page reload: keep the open chat
else startNewConversation();
