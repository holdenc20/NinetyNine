import { StyleSheet, View } from 'react-native';

import { Suit } from '@/components/suit';
import { Words } from '@/components/words';
import { space } from '@/constants/theme';
import { bidValue, suitOf } from '@/core/cards.ts';
import { useTheme } from '@/hooks/use-theme';

/** The bid as a sum: the suit of each card set aside, and what they come to. */
export function BidSum({ cards, size = 52 }: { cards: number[]; size?: number }) {
  const theme = useTheme();
  const total = bidValue(cards);
  return (
    <View
      accessible
      accessibilityLabel={`${cards.length} of 3 cards set aside. They bid ${total}`}
      style={styles.row}
    >
      {[0, 1, 2].map((i) => (
        <View key={i} style={[styles.place, { width: size + 8, height: size + 8, borderColor: theme.ink }, i < cards.length && styles.filled]}>
          {i < cards.length && <Suit suit={suitOf(cards[i])} size={size} color={theme.ink} counted={theme.ground} />}
        </View>
      ))}
      <Words kind="display" allowFontScaling={false} style={{ fontSize: size * 1.5, lineHeight: size * 1.8 }}>
        {total}
      </Words>
    </View>
  );
}

const styles = StyleSheet.create({
  row: { flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: space.m },
  place: { borderRadius: 100, borderWidth: 2, borderStyle: 'dashed', alignItems: 'center', justifyContent: 'center' },
  filled: { borderColor: 'transparent' },
});
