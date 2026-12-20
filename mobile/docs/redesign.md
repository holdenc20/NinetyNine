# The redesign

The browser game is dark navy with gold accents. The app keeps none of that look. It
was designed again from what makes 99 hard: **the cards you give up are your bid.**

![Light](screens-light.png)
![Dark](screens-dark.png)

## The idea: count the circles

New players forget what each suit bids. So the suits are drawn to say it. A club is
three circles (3), a heart two (2), a spade one (1), and a diamond has none (0).
Circles mean tricks everywhere else too: your bid is a row of empty circles that fill
as you win. Tricks over your bid turn square, so going over looks wrong at a glance.

## The look

Flat, bold print, like a 1970s paperback of card games. A few solid inks, one
heavy typeface for headlines and numbers, and no shadows, gradients or felt.

| Part | Choice | Why |
| --- | --- | --- |
| Ground | Coral, or aubergine in Dark Mode | No other card game looks like this in a list of green tables |
| Main button | Cobalt, or coral in Dark Mode | One solid button on a screen: the next thing to do |
| Suits | Four colours: blue, black, red, green | Faster to tell apart in a hand. Shape always says it too |
| Headlines | Dela Gothic One, cut down to 30 KB | Heavy and friendly. Free to use and bundle |
| Other text | The iPhone's own typeface | Follows the reader's text size |

Every text and background pair has contrast of at least 4.5 to 1.

## What changed, screen by screen

| Screen | Browser game | App |
| --- | --- | --- |
| Start | A form: two opponents and a target | Continue, one level for both bots, one-phone play, lesson |
| Bidding | What each suit bids, in a line of text. The total is on the button | The sum drawn in suits, with a large total |
| Hand | Whole cards, wrapping to fit | The same, always in two rows, with clubs first |
| Player to move | Marked on a list of three players | Their name turns solid |
| Your target | "2 of 5" | Circles, and a sentence: "Win 3 more of the last 5" |
| Result | A table of numbers | Bids turned face up, and where each point came from |
| Rules | A page of text | A tab with the rules on one page, and a four-step lesson you play |

Two things the browser game has are missing here: choosing each bot's level
separately, and matches to 50 or 200. Add them if testers ask.

## Rules for new screens

1. One solid button, at the bottom, named for what it does.
2. Headlines and numbers in the display face. Nothing else.
3. Circles mean tricks. Don't use them for decoration.
4. No boxes inside boxes. Separate things with space.
5. Tap targets are at least 44 points. Anything shown by colour is also shown by
   shape or words, and VoiceOver reads it.
6. Cards move in from where their player sits, and nothing else moves by itself.
   Reduce Motion turns that off.

Colours, sizes and timings live in `src/constants/theme.ts`.

## What's next for the design

Each step needs the one before it.

1. **See it on an iPhone.** Check symbols, the status bar, vibration, the largest
   text sizes and VoiceOver. The table's text stops growing at 125% so it fits on
   one screen. *Done when* a whole match can be played with VoiceOver alone, and
   nothing is cut off on the smallest and largest phones.
2. **Watch newcomers.** Give it to three people who don't know 99 and say nothing.
   Note where they stop. Likely places: following suit, and losing tricks on
   purpose. *Done when* three in a row finish a hand without asking.
3. **The moment a hand ends.** It's the payoff, and it's plain now. Turn the bids
   over one at a time, then land the bonus, in under two seconds and skippable.
4. **Sound.** A card landing and a bid made, following the silent switch.
5. **Icon and name.** Done: the app is called 99, and its icon is two nines of hearts,
   drawn by `scripts/make-icon.py`. The first icon, a club, is kept as `icon-club.png`.
6. **Screens for later steps.** Inviting friends and waiting for them, a lost
   connection, the ad and the unlock. Design each with the step that builds it.
