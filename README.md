# Ninety-Nine

A trick-taking card game for three, where you bid with your own cards and then
try to win *exactly* that many tricks. Play it in your browser or a terminal
against bots, including one that taught itself.

## Play

You need Python 3.9 or newer and nothing else. From this folder:

```
python3 -m ninetynine                                # in your browser
python3 -m ninetynine cli --opponents medium hard    # in the terminal
```

The browser game runs on your own computer, and nothing else can connect to it.
A match lasts until you stop the program, so you can reload the page.

## iPhone app

[`mobile/`](mobile/) is an iPhone app of the same game, with its own design: solo
play against the bots, or up to three people passing one phone. It isn't in the
App Store yet. [PLAN.md](PLAN.md) is the plan for it.

## Rules

This is David Parlett's Ninety-Nine, in the version this project has always
used: a full pack of 52 with random trumps.

1. **Deal.** Each player gets 13 cards. The other 13 are left out, unseen.
2. **Bid.** Everyone sets three cards aside, face down. Diamonds count 0, spades
   1, hearts 2 and clubs 3, and the total is the bid, from 0 to 9.
3. **Play.** The other ten cards are played in tricks. Follow suit if you can.
   The highest trump wins, or else the highest card of the suit led.
4. **Score.** Each trick is a point. Taking exactly your bid earns a bonus: 30 if
   only you did, 20 if two players did, 10 if all three did.

Bids stay hidden until the hand ends. The first player to lead moves round to the
left each hand. Once someone reaches the target (100 unless you change it) the
highest score wins, and a tie for first is played off. Parlett's optional
declared and revealed bids aren't included.

## Opponents

| Level | How it plays |
| --- | --- |
| Easy | Bids loosely and often plays without thinking |
| Medium | Counts cards and plays to its bid by rules of thumb |
| Hard | Imagines hundreds of ways the unseen cards could lie and plays each out. Considers every possible bid |
| Learned | A neural network trained by playing; see below |

None of them can see your cards or your bid. The Hint button asks the hard bot,
which sees only what you do.

How one of each does against two of another, over 3,000 hands (1,000 deals, none
used in training):

| Player | Against | Points a hand ahead of their average | Makes its bid |
| --- | --- | --- | --- |
| Easy | Random moves | +7.0 | 35% |
| Medium | Easy | +3.5 | 45% |
| Hard | Medium | +8.1 | 68% |
| Learned | Medium | +8.0 | 67% |
| Learned | Hard | +2.4 | 55% |

Each lead has a standard error of about 0.3. Learned is the strongest.

Measure any two yourself. Each deal is played from all three seats, so luck
doesn't favour either side:

```
python3 -m ninetynine arena hard medium --deals 200
```

## Training

The learned player sees only what its player could know. It is trained in two
stages, and both need PyTorch; playing against the result doesn't.

```
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[train]"
python -m ninetynine train --out runs/mine
python -m ninetynine refine --start runs/mine/best.bin --out runs/refined
```

1. `train` is a double DQN with a replay memory. It learns from each player's own
   decisions and result, and plays alongside the medium bot, whose moves it also
   learns from. The default run is 1.2 million hands, about 50 minutes on an M4
   Mac mini.
2. `refine` takes that network and improves it by PPO. It plays thousands of tables
   at once against itself, and at half of them against the medium and easy bots and
   the network it started from. The default run is 20 million hands, about 52
   minutes on the same Mac's GPU.

The network that comes with the game has been through both. The second stage took
it from slightly behind the hard bot to ahead of it.

Each stage prints its progress against the medium bot and logs it to `progress.csv`
in its folder. To play against your network, copy `runs/refined/refined.bin` over
`ninetynine/bots/learned.bin`, and over `mobile/assets/learned.bin` for the iPhone
app.

`ninetynine.rl.env.NinetyNineEnv` is a Gymnasium environment for trying other
methods.

## Checks

```
python -m pip install -e ".[dev,train]"
python -m playwright install chromium    # for the browser tests
python -m pytest                         # tests
python -m mypy                           # type check
python -m ruff check .                   # lint
python -m ruff format --check .          # formatting
```

The tests mostly play whole matches: between bots, over HTTP, typed into the
terminal and clicked in a real browser. `tests/helpers.py` holds a referee that
shares no rules code with the game. It replays each finished match from the cards
dealt and checks every bid, play, trick and score. Tests that need Playwright or
PyTorch skip if it isn't installed.

### On GitHub

`.github/workflows/checks.yml` runs the same commands on GitHub for every push
and every pull request, on Python 3.9 and 3.13. Both install everything, so
nothing is skipped there. A separate job tests the iPhone app. It starts working once the file is pushed; results show
under the repository's Actions tab and on each pull request.

A push to a branch with an open pull request runs them twice, on purpose. The push
run tests the branch as it is; the pull request run tests it merged with `main`,
which is what a merge would produce.

## Layout

| Path | What it holds |
| --- | --- |
| `ninetynine/game.py` | The rules. Everything else goes through this |
| `ninetynine/bots/` | The computer players |
| `ninetynine/session.py` | One person's match against two bots |
| `ninetynine/web.py`, `static/` | The browser game |
| `ninetynine/cli.py` | The terminal game |
| `ninetynine/arena.py` | Bots against bots |
| `ninetynine/rl/` | Training |
| `mobile/` | The iPhone app |
| `tools/fit_bidding.py` | How the bidding tables in `bots/strategy.py` were fitted |
