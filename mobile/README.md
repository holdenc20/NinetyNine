# 99 for iPhone

Expo (React Native, TypeScript). Play two bots at four levels, or pass one phone
between up to three people. It works offline and has no accounts.

![Home, the lesson, bidding, playing and a hand's result](docs/screens-light.png)

## Run it

You need Node 26.

```
npm ci
npx expo start          # press i for the Simulator, or scan the code with Expo Go
npx expo start --web    # a preview in a browser
```

`npx expo run:ios` makes a build of its own. It needs Xcode and CocoaPods.

## Check it

```
npm test                              # the rules, bots and table
npm run typecheck
npm run lint
npx expo export --platform web
python scripts/play.py --shots shots  # plays the app in a browser, with pictures
```

- **Same game as the Python version.** `recorded-games.json` holds matches played
  by the Python game. The app's engine must deal, bid, play and score every one
  the same way. Make a longer recording with `scripts/record-games.py`, and check
  it with `RECORDED=out.json npm test`.
- **Whole games through the screens.** `scripts/play.py` needs Python's
  Playwright. It plays the lesson, a match, a closed and reopened match and a
  passed phone, at three screen sizes, and adds up every score itself.
- The browser shows layout and behaviour, not how the app feels on an iPhone. It
  leaves out some symbols, vibration and VoiceOver.

## Layout

| Path | What it holds |
| --- | --- |
| `src/core/` | Rules, bots, the table and its wording. No screens, so a server could use it too |
| `src/app/` | One file for each screen |
| `src/components/` | Cards, suits, buttons and other pieces |
| `src/state/` | What's kept on the phone, and the match in progress |
| `docs/design.md` | The whole design: play, screens, look, bots and money |
| `docs/redesign.md` | The look, why it looks this way, and what's next for it |
| `docs/completion.md` | What's left before the App Store |
