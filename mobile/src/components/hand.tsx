import { StyleSheet, useWindowDimensions, View } from 'react-native';

import { CardButton } from '@/components/playing-card';
import { space } from '@/constants/theme';
import { suitOf } from '@/core/cards.ts';

const GAP = 5;

type Props = {
  cards: number[];
  onPress: (card: number) => void;
  legal?: number[];
  chosen?: number[];
  hint?: number[] | null;
  disabled?: boolean;
};

/** Your cards in two rows, so each is big enough to read and to tap. Clubs, worth the most, come first. */
export function Hand({ cards, onPress, legal, chosen = [], hint, disabled }: Props) {
  const { width, height } = useWindowDimensions();
  const order = [...cards].sort((a, b) => suitOf(b) - suitOf(a) || b - a);
  const columns = Math.max(5, Math.ceil(order.length / 2));
  const size = Math.min((width - space.l * 2 - GAP * (columns - 1)) / columns, height * 0.072);
  const half = order.length > 5 ? Math.ceil(order.length / 2) : order.length;
  return (
    <View style={styles.hand}>
      {[order.slice(0, half), order.slice(half)].map(
        (row, i) =>
          row.length > 0 && (
            <View key={i} style={styles.row}>
              {row.map((card) => (
                <CardButton
                  key={card}
                  card={card}
                  width={size}
                  onPress={onPress}
                  chosen={chosen.includes(card)}
                  hinted={hint?.includes(card)}
                  disabled={disabled || (legal ? !legal.includes(card) : false)}
                />
              ))}
            </View>
          ),
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  hand: { gap: GAP + 5, alignItems: 'center' },
  row: { flexDirection: 'row', gap: GAP },
});
