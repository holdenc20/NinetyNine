# Plan: make 99 multiplayer

A plan only. Nothing here is built, and it changes no rules. It gives the detail for step 3 of PLAN.md (#6).

## In short

Put one small server in charge of each table. Start with friends in a private room, with bots in empty seats. Add strangers later, if at all. Friends need no account. Hosting should cost $0 to $10 a month at first.

## Ways to play

| Mode | How it works | When |
| --- | --- | --- |
| Private room | One person makes a table and shares a link, QR code or short room code. Two or three people | First |
| Bots in empty seats | The host fills any seat, at a chosen level. A bot also covers for someone who drops out | First |
| Random matchmaking | A queue seats strangers, with a bot if nobody comes in about 20 seconds | Later. It needs enough players online, plus blocking and reporting |

The rules stay as they are: three players, 13 cards each, ten tricks, first to 100. Teams and four players are in #9.

## Server or phone to phone

**Use a server that is in charge.** It deals, holds every hand, checks each move and tells each phone only what that player may see. If phones connected directly, one of them would have to hold everyone's cards, and the game would stop when that phone left.

- **One engine.** `mobile/src/core` has no screens in it, so the server can run the same rules and bots. `Match.view` already gives each seat only what it may know.
- **Connection.** One WebSocket for each phone. A phone sends "bid these" or "play this", numbered so a repeat does nothing. The server replies with that player's whole view, not a change to it, so a phone can never drift out of step.
- **Bidding.** Everyone bids at once. Others see only that a player has bid. Bids are sent out when the hand ends.
- **Turn timer.** The server keeps it. Suggested: 60 seconds to bid and 30 to play, adjustable by the host or off.
- **Dropping out.** The seat is held. If its timer runs out, a bot plays that turn, and the player takes over again on return. The phone reconnects by itself with a secret saved for that seat.
- **Server restarts.** The table is saved after every move, as the app does now.
- **Updates.** Phones send their version, and an old one is asked to update.

## Accounts and invites

- **No accounts for private rooms.** A name and a random ID kept on the phone are enough. Apple makes apps with accounts offer deletion inside the app, which this avoids.
- **Invite link.** It opens the app at the table, or a web page with the App Store button and room code if the app isn't installed. This needs a domain name.
- **Later, if wanted:** Sign in with Apple, for a friends list or keeping history across phones.

## Hosting

Each table sends a few small messages a minute, so this is light work. Hard is the exception, at up to 0.4 seconds of computing a move on a Mac. Learned takes far less and is stronger, so use it for bots on the server.

| Option | Rough cost | Good | Not so good |
| --- | --- | --- | --- |
| Cloudflare Durable Objects | Free tier of 100,000 requests a day, with 20 incoming messages counted as one. Paid plans start at about $5 a month | One small object for each table, which sleeps when idle. Little to look after | Code must fit their system. On the free tier, going over the limit causes errors |
| A small Fly.io machine | About $2 to $6 a month | An ordinary program, easy to move elsewhere | One machine to watch and update |
| A Mac mini at home | Electricity | Fine for testing with friends | See below |

**Is a Mac mini big enough?** Yes, easily: it should handle far more tables than a new app will have, though this needs a load test. Size isn't the problem. Its limits are:

- **Staying up.** A power cut, a macOS update, sleep or an internet fault stops every game, with nobody there to fix it.
- **Home internet.** The address can change, and some providers don't allow servers.
- **Safety.** Don't open a port on the router. A named Cloudflare Tunnel connects outwards and hides the address. Run the server under its own limited account, with no personal files in reach. A break-in would still be a break-in at home.

**Suggested:** use the Mac mini for trials with friends, and Cloudflare or Fly.io before the App Store. Keeping the table code separate from the hosting makes that move small.

Prices were checked on December 20, 2026: [Cloudflare](https://developers.cloudflare.com/durable-objects/platform/pricing), [Fly.io](https://fly.io/docs/about/pricing/).

## Ads and the $3 purchase

- Ads pay for the server only if it stays cheap. One [estimate](https://blog.playio.co/mobile-game-ecpm-benchmarks-2026) is about a cent for each full-screen ad.
- One ad after a match, as in solo play. Never while others are waiting: each player sees it after leaving the results.
- The purchase removes ads on that person's devices only.

## Cheating and fairness

- The server never sends hidden cards, so a changed app can't show them.
- It deals using a secure source of randomness and refuses any illegal move.
- Seat secrets and room codes can't be guessed, and joining is rate limited.
- **Can't be prevented:** friends telling each other their cards. That matters little in a private room, and is a reason to leave out rankings.
- **Strangers need more:** random seating, a limit on leaving early, name filtering, blocking and reporting. No chat.

## Phases

1. **Server for one table.** The engine behind a WebSocket, with tests that play whole matches with three fake phones, including drops and repeats. *Done when* 1,000 matches finish with the right scores and no phone is ever sent a hidden card.
2. **Private rooms in the app.** Make, share, join, wait, play, with bots in empty seats. *Done when* three phones finish a match.
3. **Real-life trouble.** Rejoining, timers, lost signal, a server restart mid-hand, old versions. *Done when* a phone can be off for two minutes mid-hand and carry on.
4. **Trial with friends.** *Done when* three people go from no app to the first bid in under three minutes.
5. **Ready for launch.** Cloud hosting, alerts, a spending cap, a load test, privacy answers.
6. **Strangers,** only if people ask.

## Open questions for Casey

1. Is multiplayer free for everyone, or part of the $3 purchase? Not decided. Free makes it easier for friends to join.
2. Does the app launch with solo and one-phone play first, or wait for this?
3. Are games with strangers wanted at all?
4. What is the monthly limit for hosting?
5. Which turn timer, and should it be on by default?
6. What does "co-op versus" mean: friends against each other, or teams? (#3)
7. Any rule changes from the rules check (#20) should be settled before phase 1.
