# 99: the whole design

Updated December 20, 2026. This describes the iPhone app as it is built today, and
says so where something is only planned. [redesign.md](redesign.md) has the reasons
for the look, [completion.md](completion.md) the remaining work, and
[PLAN.md](../../PLAN.md) the reasons behind the plan.

## In short

99 is a card game for three where the cards you give up are your bid, and you then
try to win exactly that many tricks. You play two bots, or pass one phone between
friends. It works offline, with no account. It will be free with ads, and about $3
removes them for good.

## How a game plays

1. **Deal.** Each of three players gets 13 cards from a full pack. The other 13 stay
   hidden. One suit is trumps, chosen at random each hand.
2. **Bid.** Everyone secretly sets three cards aside. A diamond counts 0, a spade 1,
   a heart 2 and a club 3. The total, 0 to 9, is how many tricks you must win.
3. **Play.** The other ten cards make ten tricks. Follow suit if you can. The highest
   trump wins, or else the highest card of the suit led.
4. **Score.** Each trick is a point. Winning exactly your bid adds a bonus: 30 if only
   you did, 20 if two of you did, 10 if all three did.
5. **Win.** First to 100 takes the match. If two players reach it together the higher
   score wins, and a tie is played off.

**These aren't quite the published rules.** Parlett's three-player game uses 36 cards and
nine tricks, trumps that depend on the last hand, and bonuses for showing your bid.
Every difference is listed in [issue 20](https://github.com/holdenc20/NinetyNine/issues/20).

Two things make it interesting. Good cards are often the ones you must give up to bid
high, and once you have your bid you spend the rest of the hand trying to lose.

## Screens

| Screen | What it does |
| --- | --- |
| First open | Offers the lesson, once |
| Home | Two tabs: Play, with every way to start, and How to play |
| Lesson | Four steps, two of them played |
| Pass the phone | Who is playing, and their names |
| Table | Bidding and playing |
| Cover | Hides the cards while the phone changes hands |
| Result | What everyone bid, won and scored |
| Settings | Speed, guide, vibration, credits |

### The first open

"New to 99?" offers two buttons: "Show me how to play" and "Skip, I know 99". It's shown
once. After that the lesson never comes up by itself.

### Home

Two tabs sit along the bottom. **How to play** has the rules on one page, and the lesson.
**Play** is the one you land on.

If you left a match, "Continue your match" comes first, with the scores. Below it you
choose how strong the bots are and tap "Play two bots". "Pass the phone" and
"Settings" follow. Starting a new match asks first if it would lose an old
one.

### Solo

You play Olive and Rex, two bots at the same level:

| Level | In the app's words |
| --- | --- |
| Easy (the default) | Bids loosely and often plays without thinking |
| Medium | Counts cards and plays to its bid |
| Hard | Imagines hundreds of ways the hidden cards could lie |
| Learned | Taught itself by playing millions of hands. The toughest |

### Bidding

Your hand sits in two rows, clubs first because they bid most. Tap three cards and
they lift. Their suits appear in three circles with the total beside them, and the
button reads "Bid 5". Until then it says how many cards are left to choose. You can
change your mind until you tap it.

### Playing

- The other players are at the top, with their score and tricks won. The name of the
  one to move turns solid. Their bids stay secret.
- Trumps and the current trick are in the middle, with a line saying what is
  happening: "Your turn. Follow suit".
- Your bid is a row of empty circles that fill as you win tricks. A trick too many is a
  square. The guide puts it in words: "Win 3 more of the last 5".
- Cards you can't play are dimmed. One tap plays a card.

### Hints

The light bulb lifts the card, or the three bid cards, that the Hard bot would choose.
It knows only what you know. Hints are free and unlimited.

### The end of a hand

A headline says how you did: "You made your 4" or "You were 1 over". Below it are all
three players in order of score, with their bid cards turned up, their circles, and
where their points came from. Then it's "Next hand", or "Play again" when the match is
won.

### Passing the phone

Two people and a bot, or three people, share one phone. Between turns a cover says
"Pass the phone to Sam" and shows only what is on the table. Sam taps "I'm Sam. Show my
cards". Names are remembered for next time.

### The lesson

1. Your cards are your bid: what each suit counts.
2. Set three cards aside: bid exactly 5 from a small hand.
3. Win exactly that many: lose a trick on purpose.
4. Hit it and score: the bonuses.

The two middle steps are played, and can be skipped. The lesson ends by starting a
match against Easy.

### Settings

Speed of play (Normal or Quick), the guide, and vibration. The choices are kept when
the app closes. The match is saved after every move, so closing the app loses nothing.

## The look

Flat, bold print, like a 1970s paperback of card games. No green felt, shadows or
gradients.

![Light](screens-light.png)
![Dark](screens-dark.png)

| | Light | Dark |
| --- | --- | --- |
| Ground | Coral `#F7B6A6` | Aubergine `#241A33` |
| Panels | Pale coral `#FBD3C8` | Plum `#3A2B52` |
| Ink | `#1D1A2B` | `#FBEDE6` |
| Main button | Cobalt `#2438C7` | Coral `#F7B6A6` |

- **Circles mean tricks.** The suits are drawn so you can count their bid: three
  circles in a club, two in a heart, one in a spade, none in a diamond.
- **Cards** are white in both modes, with four suit colours: blue diamonds, black
  spades, red hearts, green clubs.
- **Type.** Dela Gothic One for headlines and numbers, and the iPhone's own typeface
  for everything else.
- **Motion.** Cards move in from where their player sits. Reduce Motion turns it off.
- **One solid button** on a screen, for the next thing to do.
- **Name.** The app is called 99. Settings credits David Parlett's Ninety-Nine.
- **Icon.** Two nines of hearts, red on white cards, on the coral ground. The launch
  screen still shows the first icon, a club.

**For everyone.** Text contrast is at least 4.5 to 1, tap targets are at least 44
points, and nothing is shown by colour alone. VoiceOver labels are written and cards
played by others are announced, but this hasn't been tried on an iPhone. Text follows
the phone's size setting; on the table it stops at 125% so everything fits.

## The bots

All four see only what a player in their seat would see. They run on the phone.

| Bot | How it works | Points a hand ahead of its opponents | Makes its bid | Matches won |
| --- | --- | --- | --- | --- |
| Easy | Medium's rules, with a loose bid and careless plays | −7.0 | 26% | 4% |
| Medium | Counts cards and follows rules of thumb | −3.9 | 35% | 11% |
| Hard | Considers every bid, then plays out hundreds of possible deals | +4.7 | 59% | 53% |
| Learned | A neural network trained by playing | +6.3 | 64% | 66% |

The figures come from 24,000 hands and 2,400 matches between the four. One player in
three would win by luck alone.

**How Learned is trained.** Training happens on a Mac, and the app carries the finished
network, a 645 KB file. It doesn't learn from people's games.

1. It learns what each card is worth from 1.2 million hands, against itself and Medium,
   by double Q-learning. About 50 minutes.
2. It then plays 20 million more hands, thousands at once, and makes choices that turned
   out better than expected more likely (proximal policy optimization). At half the
   tables it also faces Easy, Medium or its earlier self. About 52 minutes.

The second step took it from just behind Hard to clearly ahead.

**How we know the app is right.** The game was first written in Python. The app replays
matches recorded from it and must deal, bid, play and score each one identically.

## Money

**Decided:** free with ads, and one purchase of about $3 removes them.

- **Price.** $2.99, the nearest usual price. Paid once, and it works on all of that
  person's devices.
- **Free.** Every mode, bot level and hint. Paying removes ads and nothing else.
- **Where ads go.** One full-screen ad after a match ends. Never during a hand, in the
  lesson, or while friends are waiting at a shared table.
- **Restore.** Apple requires a button that brings the purchase back on a new phone.
  It will be in Settings, beside "Remove ads".
- **Privacy.** Start with ads that don't track people, so the app needn't ask
  permission to.

None of this is built. **Accounts it will need,** none opened yet:

| Account | For | Cost |
| --- | --- | --- |
| Apple Developer Program | TestFlight and the App Store | $99 a year |
| App Store Connect, with the paid-apps agreement, bank and tax details | The purchase | Included |
| Apple's Small Business Program | Apple keeps 15% instead of 30% | Free |
| An ad network, such as Google AdMob | The ads | Free. It pays you |

## Decisions

**Made:** the name is 99. It's free with ads, and about $3 removes them.

**Still open:**

1. **What does "co-op versus" mean?** The plan is friends against each other first, and
   teams of two after launch. Teams need four players, new rules and new bots, so doing
   them first moves the launch later.
2. **Which deck?** The app uses all 52 cards. Parlett's own three-player game uses 36
   cards and nine tricks. Suggested: keep 52.
3. **The permanent app ID.** It's `com.holdenc20.ninetynine` for now and can't change
   after the first upload to Apple.
4. **When?** Which comes first, this or Rested Knight?

One risk with the name: other App Store games called 99 are a different game, where a
pile mustn't pass 99. A subtitle can help, such as "Bid exactly. Win exactly."

## What's left before launch

1. **Run it on an iPhone.** It has only been checked in a phone-sized browser. Check the
   icon, vibration, VoiceOver and large text, and that Hard moves in under a second on
   an older phone.
2. **Ten testers.** If most don't start a second match unprompted, fix solo play first.
3. **Friends at one table,** each on their own phone, joining by link or QR code. It
   needs a small server, and is the biggest piece left. Solo and one-phone play could
   launch without it.
4. **Ads and the purchase,** as above.
5. **Polish.** A better moment when a hand ends, sound, and a launch screen to match the
   icon.
6. **The store.** Page, screenshots, privacy policy, support contact, App Review.

After launch: four players, then teams.
