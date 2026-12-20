import { StyleSheet, View } from 'react-native';

import { Button } from '@/components/button';
import { CardFace } from '@/components/playing-card';
import { Screen } from '@/components/screen';
import { Tally } from '@/components/tally';
import { Words } from '@/components/words';
import { space } from '@/constants/theme';
import type { Snapshot } from '@/core/table.ts';
import { resultWords, scoreWords, winnerWords } from '@/core/wording.ts';
import { useTheme } from '@/hooks/use-theme';

type Props = { snapshot: Snapshot; onNext: () => void; onAgain: () => void; onHome: () => void };

/** Every bid turned face up, and what each player scored. */
export function HandResultView({ snapshot, onNext, onAgain, onHome }: Props) {
  const theme = useTheme();
  const { seats, viewer, results, revealed, winner, target, handNumber } = snapshot;
  const result = results[results.length - 1];
  const order = [0, 1, 2].sort((a, b) => result.totals[b] - result.totals[a]);
  return (
    <Screen
      top
      footer={
        winner === null ? (
          <>
            <Button label="Next hand" onPress={onNext} />
            <Button label="Leave for now" onPress={onHome} plain />
          </>
        ) : (
          <>
            <Button label="Play again" onPress={onAgain} />
            <Button label="Home" onPress={onHome} plain />
          </>
        )
      }
    >
      <View>
        <Words kind="display">{winner === null ? resultWords(seats, viewer, result) : winnerWords(seats, viewer, winner)}</Words>
        <Words tone="quiet">
          {winner === null ? `After hand ${handNumber}. First to ${target} wins.` : `It took ${handNumber} hands.`}
        </Words>
      </View>
      {order.map((seat) => (
        <View key={seat} style={styles.player}>
          <View
            accessible
            accessibilityLabel={`${seats[seat].name}: ${result.totals[seat]} points. ${scoreWords(result, seat)}`}
            style={styles.words}
          >
            <View style={styles.line}>
              <Words kind="heading" accessibilityRole="none" style={styles.name} numberOfLines={1}>
                {seats[seat].name}
              </Words>
              <Words kind="heading" accessibilityRole="none">
                {result.totals[seat]}
              </Words>
            </View>
            <View style={[styles.track, { backgroundColor: theme.panel }]}>
              <View
                style={[
                  styles.bar,
                  { backgroundColor: theme.ink, width: `${Math.min(100, (100 * result.totals[seat]) / target)}%` },
                ]}
              />
            </View>
          </View>
          <View style={styles.line}>
            <View style={styles.cards}>
              {revealed?.[seat].map((card) => (
                <CardFace key={card} card={card} width={38} />
              ))}
            </View>
            <View style={styles.why}>
              <Tally won={result.won[seat]} bid={result.bids[seat]} />
              <Words kind="small">{scoreWords(result, seat)}</Words>
            </View>
          </View>
        </View>
      ))}
    </Screen>
  );
}

const styles = StyleSheet.create({
  player: { gap: space.m },
  words: { gap: space.xs },
  line: { flexDirection: 'row', alignItems: 'center', gap: space.m },
  name: { flex: 1 },
  track: { height: 8, borderRadius: 4, overflow: 'hidden' },
  bar: { height: 8, borderRadius: 4 },
  cards: { flexDirection: 'row', gap: 4 },
  why: { flex: 1, gap: 6 },
});
