# What's left to finish the app

This follows the steps in [PLAN.md](../../PLAN.md), which has the reasons. The
issue numbers are this repository's.

## Built

- Rules and all four bots in TypeScript. 3,010 matches recorded from the Python
  game (18,404 hands) come out the same, card for card.
- Solo play, one-phone play for two or three people, hints, a lesson, settings,
  and matches that survive closing the app.
- Light and dark, and layouts from the iPhone SE's size to the Pro Max's.
- Tests on GitHub, including whole matches played through the screens in a browser.

## Not yet checked

- **It hasn't run on an iPhone or in the Simulator.** Everything above was checked
  in a browser the size of a phone.
- **Hard's speed on an older iPhone.** On a Mac without JavaScript's speed-ups,
  which is closer to how an iPhone runs it, a bid takes at most 0.26 seconds and a
  card 0.13. The limit is one second.

## Left to do

| Step | What | Needs from Casey | Done when |
| --- | --- | --- | --- |
| A. iPhone check (#4, #5) | Run it in the Simulator and on a real phone, time Hard, fix what differs | An iPhone, the older the better | A match plays through, and Hard moves in under a second |
| B. Ten testers (#5) | Give it to about ten people | Ten people, and TestFlight, which needs Apple's developer program | Most start a second match without being asked. If not, fix solo play before C |
| C. Friends' tables (#6) | A server that holds the cards, joining by link or QR code, bots for empty seats, rejoining | A budget for the server | Three people go from no app to the first bid in under three minutes |
| D. Ads and the unlock (#7) | One ad after a match, the purchase, Restore | Price, App Store Connect and an ad account | A test purchase removes ads and survives a reinstall |
| E. Launch (#8) | Name, icon, store page, privacy answers, App Review | Name, support contact | It's on the App Store |
| F. After launch (#9) | Four players, then teams | | |

A needs nothing bought. B onwards needs Apple's developer program.

**C can reuse the engine.** `src/core` has no screens in it, and `Match.view`
already gives each player only what they may know. The new work is the server, the
connection and the invitations.

## Decisions still open (#3)

1. What "co-op versus" means: friends against each other first and teams after
   launch, as planned, or teams sooner?
2. The price of the unlock. Suggested: $2.99, once.
3. The name. The app says "Ninety-Nine" for now.
4. The deck. The app uses all 52 cards, like the Python game.
5. The bundle ID, the app's permanent name at Apple. `com.holdenc20.ninetynine` is
   a placeholder. It can't change after the first upload.
