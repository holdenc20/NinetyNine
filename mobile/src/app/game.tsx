import { useRouter } from 'expo-router';
import { useEffect, useState } from 'react';
import { AccessibilityInfo, Platform, StyleSheet, useWindowDimensions, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { BidSum } from '@/components/bid-sum';
import { Button, IconButton } from '@/components/button';
import { Hand } from '@/components/hand';
import { HandResultView } from '@/components/hand-result';
import { CardFace } from '@/components/playing-card';
import { Screen } from '@/components/screen';
import { Suit } from '@/components/suit';
import { Tally } from '@/components/tally';
import { TrickArea } from '@/components/trick-area';
import { Words } from '@/components/words';
import { radius, space } from '@/constants/theme';
import { bidValue, cardWords } from '@/core/cards.ts';
import type { Snapshot, Table } from '@/core/table.ts';
import { goalWords, trumpWords, turnWords } from '@/core/wording.ts';
import { useTheme } from '@/hooks/use-theme';
import { currentTable, startTable, useSnapshot } from '@/state/current-table';
import { feel } from '@/state/feel';
import { useSettings } from '@/state/settings';

/** The table has to fit on one screen, so its text grows only this far. */
const FIT = { maxFontSizeMultiplier: 1.25 };

export default function Game() {
  const router = useRouter();
  const [table, setTable] = useState(currentTable);

  useEffect(() => {
    if (!table) router.replace('/');
  }, [table, router]);

  if (!table) return null;
  const again = () => setTable(startTable(table.snapshot.seats));
  return <Playing key={table.id} table={table} onHome={() => router.back()} onAgain={again} />;
}

function Playing({ table, onHome, onAgain }: { table: Table; onHome: () => void; onAgain: () => void }) {
  const snapshot = useSnapshot(table);
  const { view, results, finished, viewer, seats, covered } = snapshot;

  useEffect(() => {
    table.start();
    return () => table.stop();
  }, [table]);

  useAnnouncements(snapshot);

  const over = view.phase === 'over' && !finished;
  useEffect(() => {
    if (!over) return;
    const { bids, won } = results[results.length - 1];
    if (bids[viewer] === won[viewer]) feel.made();
    else feel.missed();
    // Once, when a hand ends.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [over]);

  if (over) return <HandResultView snapshot={snapshot} onNext={() => table.nextHand()} onAgain={onAgain} onHome={onHome} />;
  if (covered && !finished) return <Cover snapshot={snapshot} onShow={() => table.uncover()} onHome={onHome} />;
  // A new key for each player and phase, so nobody's choice is left for the next.
  return <Turn key={`${viewer}${view.phase}${seats.length}`} table={table} snapshot={snapshot} onHome={onHome} />;
}

/** Waits for what VoiceOver is already saying. The browser preview can't. */
function announce(words: string): void {
  if (Platform.OS === 'web') AccessibilityInfo.announceForAccessibility(words);
  else AccessibilityInfo.announceForAccessibilityWithOptions(words, { queue: true });
}

/** Tells VoiceOver what the others play, since nothing is focused when they do. */
function useAnnouncements({ view, finished, viewer, seats }: Snapshot) {
  const played = view.tricks.length * 3 + view.trick.length;
  useEffect(() => {
    if (!played) return;
    const { leader, cards } = view.trick.length ? { leader: view.leader, cards: view.trick } : view.tricks[view.tricks.length - 1];
    const seat = (leader + cards.length - 1) % 3;
    const said = seat === viewer ? [] : [`${seats[seat].name} played the ${cardWords(cards[cards.length - 1])}`];
    if (finished) said.push(finished.winner === viewer ? 'You won the trick' : `${seats[finished.winner].name} won the trick`);
    if (said.length) announce(said.join('. '));
    // Only when a card lands.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [played]);
}

function Turn({ table, snapshot, onHome }: { table: Table; snapshot: Snapshot; onHome: () => void }) {
  const theme = useTheme();
  const insets = useSafeAreaInsets();
  const { height } = useWindowDimensions();
  const { guide } = useSettings();
  const [chosen, setChosen] = useState<number[]>([]);
  const [thinking, setThinking] = useState(false);
  const { seats, viewer, view, finished, yourTurn, scores, hint, handNumber } = snapshot;
  const bidding = view.phase === 'bidding';
  const bid = bidValue(view.discards);
  const roomy = height > 750;

  const choose = (card: number) => {
    if (chosen.includes(card)) setChosen(chosen.filter((c) => c !== card));
    else if (chosen.length < 3) setChosen([...chosen, card]);
    else return;
    feel.pick();
  };
  const play = (card: number) => {
    feel.play();
    table.play(card);
  };
  const askHint = async () => {
    setThinking(true);
    try {
      await table.askHint();
    } finally {
      setThinking(false);
    }
  };

  return (
    <View
      style={[
        styles.table,
        { backgroundColor: theme.ground, paddingTop: insets.top, paddingBottom: Math.max(insets.bottom, space.m) },
      ]}
    >
      <View style={styles.top}>
        <IconButton symbol="xmark" label="Leave the table. Your match is saved" onPress={onHome} />
        <Words {...FIT} kind="strong">
          Hand {handNumber}
        </Words>
        <IconButton
          symbol={thinking ? 'ellipsis' : 'lightbulb'}
          label={thinking ? 'Thinking' : 'Suggest a move'}
          onPress={askHint}
          disabled={!yourTurn || thinking}
        />
      </View>

      <View style={styles.others}>
        {[1, 2].map((step) => {
          const seat = (viewer + step) % 3;
          const on = !bidding && !finished && view.turn === seat;
          const color = on ? theme.ground : theme.ink;
          return (
            <View
              key={seat}
              accessible
              accessibilityLabel={`${seats[seat].name}. ${scores[seat]} points. ${view.won[seat]} tricks won this hand`}
              style={[styles.other, { backgroundColor: on ? theme.ink : theme.panel }]}
            >
              <View style={styles.line}>
                <Words {...FIT} kind="strong" numberOfLines={1} style={[styles.grow, { color }]}>
                  {seats[seat].name}
                </Words>
                <Words {...FIT} kind="strong" style={{ color }}>
                  {scores[seat]}
                </Words>
              </View>
              <Words {...FIT} kind="small" style={{ color }}>
                {bidding ? 'Bid is secret' : `Won ${view.won[seat]}`}
              </Words>
            </View>
          );
        })}
      </View>

      <View style={styles.middle}>
        <View style={styles.trump}>
          <Suit suit={view.trump} size={30} color={theme.ink} />
          <Words {...FIT} kind="heading">
            {trumpWords(view.trump)}
          </Words>
        </View>
        {bidding ? (
          <BidSum cards={yourTurn ? chosen : view.discards} size={roomy ? 56 : 44} />
        ) : (
          <TrickArea
            cards={finished?.cards ?? view.trick}
            leader={finished?.leader ?? view.leader}
            winner={finished?.winner}
            viewer={viewer}
            width={roomy ? 74 : 54}
          />
        )}
        <Words {...FIT} kind="strong" style={styles.centered}>
          {turnWords(snapshot)}
        </Words>
      </View>

      <View style={styles.you}>
        <View style={styles.line}>
          <Words {...FIT} kind="strong" numberOfLines={1} style={styles.grow}>
            {seats[viewer].name}
          </Words>
          <Words {...FIT} kind="strong" accessibilityLabel={`${scores[viewer]} points`}>
            {scores[viewer]}
          </Words>
        </View>
        {!bidding && (
          <View style={styles.line} accessible accessibilityLabel={`Bid ${bid}, won ${view.won[viewer]}`}>
            <Tally won={view.won[viewer]} bid={bid} size={16} />
            <Words {...FIT} kind="small" style={styles.goal}>
              {guide ? goalWords(bid, view.won[viewer], view.tricks.length) : `Won ${view.won[viewer]} of ${bid}`}
            </Words>
          </View>
        )}
      </View>

      <Hand
        cards={view.hand}
        onPress={bidding ? choose : play}
        legal={bidding || !yourTurn ? undefined : view.legal}
        chosen={chosen}
        hint={hint}
        disabled={!yourTurn}
      />

      {bidding && (
        <Button
          label={!yourTurn ? 'Bid set' : chosen.length === 3 ? `Bid ${bidValue(chosen)}` : `Choose ${3 - chosen.length} more`}
          disabled={!yourTurn || chosen.length < 3}
          onPress={() => table.bid(chosen)}
        />
      )}
    </View>
  );
}

/** Shown while the phone changes hands. Nothing on it is secret. */
function Cover({ snapshot, onShow, onHome }: { snapshot: Snapshot; onShow: () => void; onHome: () => void }) {
  const theme = useTheme();
  const { seats, viewer, view, scores, handNumber } = snapshot;
  const { name } = seats[viewer];
  const last = view.tricks[view.tricks.length - 1];
  const shown = view.trick.length ? { leader: view.leader, cards: view.trick } : last;
  return (
    <Screen
      top
      footer={
        <>
          <Button label={`I’m ${name}. Show my cards`} onPress={onShow} />
          <Button label="Leave for now" onPress={onHome} plain />
        </>
      }
    >
      <View style={styles.trump}>
        <Suit suit={view.trump} size={26} color={theme.ink} />
        <Words kind="strong">{trumpWords(view.trump)}</Words>
      </View>
      <Words kind="display" style={styles.pass}>
        Pass the phone to {name}
      </Words>
      {shown ? (
        <View style={styles.group}>
          <Words>{view.trick.length ? 'On the table' : `${seats[last.winner].name} won the last trick`}</Words>
          <View style={styles.cards}>
            {shown.cards.map((card, i) => (
              <View key={card} accessible accessibilityLabel={`${seats[(shown.leader + i) % 3].name}, ${cardWords(card)}`} style={styles.played}>
                <CardFace card={card} width={72} marked={!view.trick.length && (shown.leader + i) % 3 === last.winner} />
                <Words kind="small" numberOfLines={1}>
                  {seats[(shown.leader + i) % 3].name}
                </Words>
              </View>
            ))}
          </View>
        </View>
      ) : (
        <Words>
          Hand {handNumber}. {seats.map((seat, i) => `${seat.name} ${scores[i]}`).join(', ')}.
        </Words>
      )}
    </Screen>
  );
}

const styles = StyleSheet.create({
  table: { flex: 1, paddingHorizontal: space.l, gap: space.m },
  top: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginHorizontal: -space.s },
  others: { flexDirection: 'row', gap: space.m },
  other: { flex: 1, borderRadius: radius.control, borderCurve: 'continuous', paddingHorizontal: space.m, paddingVertical: space.s },
  line: { flexDirection: 'row', alignItems: 'center', gap: space.s },
  grow: { flex: 1 },
  middle: { flex: 1, justifyContent: 'space-evenly' },
  trump: { flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: space.s },
  centered: { textAlign: 'center' },
  you: { gap: space.xs },
  goal: { flex: 1, textAlign: 'right' },
  pass: { fontSize: 44, lineHeight: 54 },
  group: { gap: space.m },
  cards: { flexDirection: 'row', gap: space.l },
  played: { gap: space.xs, alignItems: 'center', maxWidth: 90 },
});
