# Plan: 99 for iPhone

Updated Dec 19, 2026

**Where it stands:** steps 1 and 2 are built in [`mobile/`](mobile/) and checked in
a browser, but not yet on an iPhone. [The whole design](mobile/docs/design.md) and
[what's left](mobile/docs/completion.md) each have their own page.

## Summary

Build an iPhone app for playing 99, David Parlett's trick-taking game of exact
bidding, alone against bots or together with friends.

- **Who it's for:** people who like trick-taking games, and groups who want to
  play cards when nobody has a deck. Everyone downloads the app and joins one
  table.
- **Ways to play:** you against bots, friends against each other, and friends on
  the same side.
- **Price:** free with ads. One purchase removes the ads for good.
- **Starting point:** the Python game in this repo. Its rules, bots and tests
  carry over; its screens don't.
- **Order:** solo play first, then friends at one table, then ads and the
  unlock, then launch. Teams of two come after launch.

## What Casey asked for

| In Casey's words | In this plan |
| --- | --- |
| "AI versus the player" | Solo play against bots, at four levels. Works offline |
| "co-op versus" | Read as two things: friends against each other, and friends teamed up. See decision 1 |
| "multiple people on the app" | A shared table: one person starts it, the others join by link or QR code |
| "free and paid unlock to remove ads" | Everything is free to play. A one-time purchase removes ads |
| "just have everyone download" it | Joining takes a download and one tap, with no account |

## Ways to play

| Mode | Players | When |
| --- | --- | --- |
| Solo | You and two bots | Version 1 |
| Friends | Three people, or two and a bot, each on their own phone | Version 1 |
| One phone | Up to three people passing a phone, with each hand hidden between turns. Needs no internet | Version 1 |
| Four players | Any mix of people and bots | After launch |
| Teams | Two against two | After launch |

**Teams has ready-made rules.** Parlett's [partnership
version](https://www.parlettgames.uk/oricards/ninety9.html) is for four players.
It deals 13 cards each and plays ten tricks, as this project already does. Bids are
turned face up before play, so partners can help each other, and a side scores 30
when both partners make their bids. It needs four-player rules and bots, so it
waits until three-player games work well.

**Group size.** Version 1 seats three. A fourth friend can't join until
four-player games arrive, which is the main reason to do those soon after launch.

## What carries over

| In this repo now | In the app |
| --- | --- |
| Rules (`game.py`) | Rewritten in TypeScript. The Python version stays as the reference: both must give the same result for thousands of recorded games |
| Easy, Medium and Hard bots | Rewritten, with Hard's bidding fixed first (below) |
| Learned bot | The trained network is reused as it is, for three players only. Four players needs new training |
| Referee and whole-match tests | Rewritten, and run on GitHub as now |
| Browser and terminal games | Kept for testing. They aren't part of the app |

**Bot weak spots to fix on the way,** from the 24,000-hand tournament:

- Done: Hard looked at only 30 of 286 possible bids, and the best one was missing
  65% of the time. It now checks them all quickly, then studies the best few.
- Done: Learned bid better than Hard but played its cards worse. More training, by
  a second method, has put it ahead of Hard.

## How to build it

- **Expo and TypeScript,** the same setup as Rested Knight, so its build, purchase
  and GitHub checks setup can be reused.
- **The rules are one separate module,** with no screens in it. The phone uses it
  for solo play and the server uses it for friends' tables.
- **A small server runs shared tables.** It holds the cards, checks every move and
  sends each phone only what that player may see. It also lets someone whose phone
  drops out rejoin.
- **Bots run on the phone** in solo games. Hard takes up to 0.4 seconds a move on a
  Mac; time it on an older iPhone early, since that could limit how hard it thinks.

Two other ways to connect phones were considered:

| Option | Why not first |
| --- | --- |
| Apple's Game Center | No server to run, but players must sign in to it, one player's phone would hold everyone's cards, and it rules out Android later |
| Phone to phone, with no internet | Apple has [deprecated](https://developer.apple.com/documentation/multipeerconnectivity) the simple way to do this. One-phone play covers having no signal |

**Joining without a download.** An [App
Clip](https://developer.apple.com/documentation/appclip/choosing-the-right-functionality-for-your-app-clip)
could let friends scan a code and play at once. One opened by a QR code must stay
under 15 to 25 MB, depending on the iOS version, and it [can't show
ads](https://developer.apple.com/app-store/review/guidelines/). Try it after
launch if people drop out at the download step.

## Free and paid

- **Free:** every mode and every bot level, with ads.
- **Paid:** one purchase removes ads for good, on all of that person's devices.
  About $3, so $2.99 (decision 2).
- **Where ads go:** one full-screen ad after a match ends. Never during a hand, and
  never while friends are waiting on a shared table.
- **Friends pay for themselves.** One person's purchase removes ads on their
  phone only.

**Rules from Apple** ([App Review
Guidelines](https://developer.apple.com/app-store/review/guidelines/)):

- The unlock must use Apple's in-app purchase and include a Restore button.
- Full-screen ads need a clear close button, and people must be able to report a
  bad ad.
- Tracking people for ads needs their permission, and the app must work fully if
  they say no. Start with ads that don't track.

**What it might earn.** One [ad-industry
estimate](https://blog.playio.co/mobile-game-ecpm-benchmarks-2026) puts US
full-screen iPhone ads near $9.64 per 1,000 shown, or about a cent a match. A $2.99
unlock leaves about $2.54 after Apple's 15% small-business rate, the same as
roughly 260 ads. So the unlock matters more than the ads, and gentler ads cost
little.

**Costs:** Apple's developer fee of $99 a year, which also covers Rested Knight, and
the table server. Price the server before step 3.

## Steps

1. **Rules and bots in TypeScript.** Port them, fix Hard's bidding, and check them
   against recorded Python games.
   *Done when* every recorded game matches and Hard moves in under a second on an
   older iPhone.
2. **Solo app.** Deal, bid, play and score screens, a first-game tutorial, hints,
   and games that survive closing the app. Add one-phone play.
   *Done when* someone who has never played 99 finishes a match without help.
3. **Friends' tables.** The server, joining by link or QR code, bots for empty
   seats, and rejoining after a lost connection.
   *Done when* three people in one room go from no app to the first bid in under
   three minutes, and a phone can drop out and come back mid-hand.
4. **Ads and the unlock.** The ad after a match, the purchase, Restore, and the
   privacy details Apple asks for.
   *Done when* a test purchase removes ads and survives a reinstall.
5. **Beta and launch.** Friends and family through TestFlight, then App Review.
   *Done when* it's on the App Store.
6. **After launch.** Four players, then teams. Then, depending on what people ask
   for: App Clip, play with strangers, Android.

**Go/no-go after step 2:** give the solo app to about ten people. Carry on to the
server if most of them start a second match without being asked.

## Not in version 1

Play with strangers, chat, accounts, rankings, Android, iPad layouts, and Parlett's
declared and revealed bids. Leaving out chat and strangers also avoids needing
moderation.

## Risks

| Risk | What to do |
| --- | --- |
| People searching for "99" want a different game. The App Store's 99 card apps found so far are [the adding game](https://apps.apple.com/us/app/99-card-game/id1372306896), where the pile mustn't pass 99 | Say what this one is in the store subtitle and screenshots (decision 3) |
| 99 is hard to learn: the suits are the bid | Tutorial in step 2, tested on people new to it |
| Shared tables take longer to build than expected | Solo and one-phone play can launch without them |
| Nobody else has the app | Bots fill empty seats, so two friends are enough |
| Using someone else's game | Rules generally can't be copyrighted, and [Board Game Arena](https://en.boardgamearena.com/gamepanel?game=ninetynine) lists it as public domain. Write our own rules text, credit Parlett, and consider a courtesy note to whoever runs his site. This isn't legal advice |

## Decisions for Casey

1. **What does "co-op versus" mean?** This plan covers friends against each other in
   version 1 and two-against-two teams after launch. If teams matter most, they
   move up to step 3 and launch moves later.
2. **Price of the unlock.** Decided: about $3, once.
3. **The name.** Decided: 99. Use the store subtitle to set it apart from the adding
   game.
4. **Which deck?** This project uses all 52 cards for three players. Parlett's own
   [three-player rules](https://www.pagat.com/exact/99.html) use 36 cards and nine
   tricks. Suggested: keep 52, so three and four players feel the same.
5. **When, next to Rested Knight?** There are no dates here because that depends on
   which app comes first.
