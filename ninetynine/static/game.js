// Draws the state the server sends and asks for moves. The rules live in
// ninetynine/game.py; nothing here decides what is legal.
"use strict";

const SUITS = ["♦", "♠", "♥", "♣"];
const SUIT_NAMES = ["diamonds", "spades", "hearts", "clubs"];
const RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"];
const LEVELS = { easy: "Easy", medium: "Medium", hard: "Hard", learned: "Learned" };
const NAMES = ["You", "Left", "Right"];
const YOU = 0;

// How long a bot seems to think, and how long a finished trick stays put.
const params = new URLSearchParams(location.search);
const speed = params.has("fast") ? 0 : 1;
const THINK = 550 * speed;
const ADMIRE = 1300 * speed;

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

let game = null;
let picked = new Set();
let hinted = [];
let busy = false;
// Set while a finished trick is on show, before the next card is played.
let lingering = false;

async function ask(action, data) {
  const options = data && {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  };
  let response;
  try {
    response = await fetch(`/api/${action}`, options);
  } catch {
    throw new Error("The game has stopped. Start it again, then reload this page.");
  }
  const reply = await response.json();
  if (!response.ok) throw new Error(reply.error);
  return reply;
}

// Send a move, then let the bots answer until it's your turn again.
async function act(action, data = {}) {
  if (busy) return;
  busy = true;
  $("error").hidden = true;
  hinted = [];
  try {
    if (action !== "state") {
      // Draw at once so the cards can't be clicked twice.
      if (game) draw();
      const body = action === "new" ? data : { ...data, version: game.version };
      const before = game;
      game = (await ask(action, body)).game;
      picked.clear();
      await settle(before);
    } else {
      game = (await ask("state")).game;
    }
    while (game && game.phase === "playing" && game.turn !== YOU) {
      draw();
      await sleep(THINK);
      const before = game;
      game = (await ask("advance", { version: game.version })).game;
      await settle(before);
    }
  } catch (error) {
    $("error").textContent = error.message;
    $("error").hidden = false;
  }
  busy = false;
  draw();
}

// Show a trick that has just been finished for a moment.
async function settle(before) {
  const finished = before && game && before.hand_number === game.hand_number &&
    game.tricks_played > before.tricks_played;
  if (!finished) return;
  lingering = true;
  draw();
  await sleep(ADMIRE);
  lingering = false;
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function cardName(card) {
  const rank = { J: "jack", Q: "queen", K: "king", A: "ace" }[RANKS[card % 13]] || RANKS[card % 13];
  return `${rank} of ${SUIT_NAMES[Math.floor(card / 13)]}`;
}

function cardNode(card, tag = "div") {
  const suit = Math.floor(card / 13);
  const node = element(tag, `card${suit % 2 === 0 ? " red" : ""}`);
  node.append(element("span", "", RANKS[card % 13]), element("span", "suit", SUITS[suit]));
  node.dataset.card = card;
  if (tag === "button") {
    node.type = "button";
    node.setAttribute("aria-label", cardName(card));
  } else {
    node.setAttribute("role", "img");
    node.setAttribute("aria-label", cardName(card));
  }
  return node;
}

function draw() {
  $("start").hidden = game !== null;
  $("table").hidden = game === null;
  $("new-button").hidden = game === null;
  if (!game) return;

  const over = game.phase === "over" && !lingering;
  $("hand-number").textContent = `Hand ${game.hand_number}, playing to ${game.target}`;
  $("trump").textContent = `${SUITS[game.trump]} ${SUIT_NAMES[game.trump]}`;
  drawPlayers(over);
  drawTrick();
  $("trick").hidden = over;
  $("result").hidden = !over;
  if (over) drawResult();
  drawHand();
  $("hand").hidden = over;
  $("message").hidden = over;

  const bidding = game.phase === "bidding";
  const yours = !busy && !lingering && game.legal.length > 0;
  $("message").textContent = message(over, yours);
  $("bid-cards").hidden = !bidding;
  $("bid-cards").textContent = `${picked.size} of 3 cards chosen`;
  $("bid-button").hidden = !bidding;
  $("bid-button").disabled = busy || picked.size !== 3;
  $("bid-button").textContent = picked.size === 3 ? `Bid ${pickedValue()}` : "Bid";
  $("hint-button").hidden = game.phase === "over";
  $("hint-button").disabled = !yours;
  $("next-button").hidden = !over;
  $("next-button").disabled = busy;
  $("next-button").textContent = game.winner === null ? "Next hand" : "New match";
}

function pickedValue() {
  return [...picked].reduce((sum, card) => sum + Math.floor(card / 13), 0);
}

function message(over, yours) {
  if (over) return "";
  if (lingering) {
    const winner = game.last_trick.winner;
    return winner === YOU ? "You take the trick." : `${NAMES[winner]} takes the trick.`;
  }
  if (game.phase === "bidding") {
    return busy ? "Everyone is bidding…" : "Set three cards aside: ♦ 0, ♠ 1, ♥ 2, ♣ 3. Their total is your bid.";
  }
  if (!yours) return game.turn === YOU ? "" : `${NAMES[game.turn]} is playing…`;
  if (game.trick.length === 0) return "Your lead.";
  const led = Math.floor(game.trick[0][1] / 13);
  const following = game.legal.every((card) => Math.floor(card / 13) === led);
  return following ? `Your turn. Follow ${SUIT_NAMES[led]}.` : `Your turn. You have no ${SUIT_NAMES[led]}, so play anything.`;
}

function drawPlayers(over) {
  for (const box of document.querySelectorAll(".player")) {
    const seat = Number(box.dataset.seat);
    const acting = !lingering && (game.phase === "playing" ? game.turn === seat : game.phase === "bidding" && seat === YOU);
    box.classList.toggle("turn", acting);
    const name = element("div", "name");
    name.append(element("span", "", NAMES[seat]));
    if (seat !== YOU) name.append(element("span", "level", LEVELS[game.opponents[seat - 1]]));
    const tricks = element("div", "facts tricks");
    const bid = over ? game.results[game.results.length - 1].bids[seat] : seat === YOU ? game.bid : null;
    tricks.append("Tricks ", element("b", "", game.won[seat]));
    if (bid !== null) tricks.append(" of ", element("b", "", bid));
    const score = element("div", "facts score");
    // While the last trick is still on show, so is the score before it.
    const last = game.results[game.results.length - 1];
    const pending = lingering && game.phase === "over" ? last.scores[seat] : 0;
    score.append("Score ", element("b", "", game.scores[seat] - pending));
    box.replaceChildren(name, tricks, score);
  }
}

function drawTrick() {
  const cards = new Map(lingering ? game.last_trick.cards : game.trick);
  for (const slot of document.querySelectorAll(".slot")) {
    const seat = Number(slot.dataset.seat);
    const card = cards.get(seat);
    if (card === undefined) {
      slot.replaceChildren();
      continue;
    }
    // Keep a card that is already there, so only new ones move.
    let node = slot.firstElementChild;
    if (!node || Number(node.dataset.card) !== card) {
      node = cardNode(card);
      node.classList.add("new");
      slot.replaceChildren(node);
    }
    node.classList.toggle("winner", lingering && game.last_trick.winner === seat);
  }
}

function drawHand() {
  const focused = document.activeElement?.closest("#hand") && document.activeElement.dataset.card;
  const legal = new Set(busy || lingering ? [] : game.legal);
  const nodes = game.hand.map((card) => {
    const node = cardNode(card, "button");
    node.disabled = !legal.has(card);
    node.classList.toggle("hinted", hinted.includes(card));
    if (game.phase === "bidding") {
      node.classList.toggle("picked", picked.has(card));
      node.setAttribute("aria-pressed", picked.has(card));
    }
    return node;
  });
  $("hand").classList.toggle("waiting", legal.size === 0);
  $("hand").replaceChildren(...nodes);
  if (focused) $("hand").querySelector(`[data-card="${focused}"]`)?.focus();
}

function drawResult() {
  const result = game.results[game.results.length - 1];
  const made = result.bids.map((bid, seat) => bid === result.won[seat]);
  let title = made[YOU] ? `You made your bid: ${result.scores[YOU]} points` : `You bid ${result.bids[YOU]} and took ${result.won[YOU]}`;
  if (game.winner !== null) {
    title = game.winner === YOU ? "You win the match" : `${NAMES[game.winner]} wins the match`;
  }
  const table = element("table");
  const head = element("thead");
  const row = element("tr");
  for (const label of ["Player", "Set aside", "Bid", "Won", "Points", "Total"]) {
    const cell = element("th", label === "Set aside" ? "aside" : "", label);
    cell.scope = "col";
    row.append(cell);
  }
  head.append(row);
  const body = element("tbody");
  NAMES.forEach((name, seat) => {
    const line = element("tr");
    const label = element("th", made[seat] ? "made" : "", made[seat] ? `${name} ✓` : name);
    label.scope = "row";
    const aside = game.revealed[seat].map((card) => RANKS[card % 13] + SUITS[Math.floor(card / 13)]).join(" ");
    line.append(label, element("td", "aside", aside));
    for (const value of [result.bids[seat], result.won[seat], result.scores[seat], result.totals[seat]]) {
      line.append(element("td", "", value));
    }
    body.append(line);
  });
  table.append(head, body);
  $("result").replaceChildren(element("h2", "", title), table);
}

$("hand").addEventListener("click", (event) => {
  const node = event.target.closest(".card");
  if (!node || node.disabled || busy) return;
  const card = Number(node.dataset.card);
  if (game.phase === "playing") {
    act("play", { card });
    return;
  }
  if (picked.has(card)) picked.delete(card);
  else if (picked.size < 3) picked.add(card);
  draw();
});

$("bid-button").addEventListener("click", () => act("bid", { cards: [...picked] }));

$("next-button").addEventListener("click", () => {
  if (game.winner === null) act("next");
  else chooseMatch();
});

$("hint-button").addEventListener("click", async () => {
  if (busy) return;
  busy = true;
  $("hint-button").disabled = true;
  try {
    hinted = (await ask("hint", { version: game.version })).hint ?? [];
  } catch (error) {
    $("error").textContent = error.message;
    $("error").hidden = false;
  }
  busy = false;
  if (game.phase === "bidding" && hinted.length) picked = new Set(hinted);
  draw();
});

function chooseMatch() {
  game = null;
  picked.clear();
  draw();
}

$("new-button").addEventListener("click", () => {
  if (busy) return;
  const unfinished = game && game.winner === null;
  if (!unfinished || confirm("Leave this match and start another?")) chooseMatch();
});

$("rules-button").addEventListener("click", () => $("rules").showModal());

$("start-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const form = new FormData(event.target);
  const data = { opponents: [form.get("left"), form.get("right")], target: Number(form.get("target")) };
  const seed = params.get("seed");
  if (seed !== null && /^\d+$/.test(seed)) data.seed = Number(seed);
  act("new", data);
});

for (const select of document.querySelectorAll("#start-form select:not([name=target])")) {
  for (const [level, label] of Object.entries(LEVELS)) select.append(new Option(label, level, level === "medium", level === "medium"));
}

act("state");
