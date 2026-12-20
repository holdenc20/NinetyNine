import { StyleSheet, View } from 'react-native';

import { useTheme } from '@/hooks/use-theme';

type Props = {
  won: number;
  /** Leave out while it's a secret. */
  bid?: number;
  size?: number;
};

/**
 * Tricks as circles: filled once won, outlined while still needed. A trick over
 * the bid is a square, so going over shows by shape and not just by count.
 */
export function Tally({ won, bid, size = 14 }: Props) {
  const theme = useTheme();
  const places = Math.max(won, bid ?? 0);
  return (
    <View style={styles.row} accessible={false}>
      {Array.from({ length: places }, (_, i) => {
        const over = bid !== undefined && i >= bid;
        return (
          <View
            key={i}
            style={{
              width: size,
              height: size,
              borderRadius: over ? 2 : size / 2,
              borderWidth: 2,
              borderColor: theme.ink,
              backgroundColor: i < won ? theme.ink : 'transparent',
              marginLeft: over && i === bid ? size / 2 : 0,
            }}
          />
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({ row: { flexDirection: 'row', flexWrap: 'wrap', gap: 4, minHeight: 14 } });
