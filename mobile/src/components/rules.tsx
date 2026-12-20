import { StyleSheet, View } from 'react-native';

import { Suit } from '@/components/suit';
import { Words } from '@/components/words';
import { space } from '@/constants/theme';
import { useTheme } from '@/hooks/use-theme';

const RULES = [
  ['Bid', 'Set three of your 13 cards aside. Their suits add up to your bid.'],
  ['Play', 'Follow the suit that was led if you can. The highest trump wins the trick, or else the highest card of that suit.'],
  ['Score', 'Every trick is a point. Winning exactly your bid adds 30, or 20 if two of you do it, or 10 if all three do.'],
  ['Win', 'The first player to 100 wins the match.'],
];

/** The whole game on one page, to look things up in. */
export function Rules() {
  const theme = useTheme();
  return (
    <>
      <View style={styles.suits}>
        {['Diamonds', 'Spades', 'Hearts', 'Clubs'].map((name, suit) => (
          <View key={name} accessible accessibilityLabel={`${name} bid ${suit}`} style={styles.suit}>
            <Suit suit={suit} size={44} color={theme.ink} counted={theme.ground} />
            <Words kind="heading" accessibilityRole="none">
              {suit}
            </Words>
          </View>
        ))}
      </View>
      {RULES.map(([name, words]) => (
        <View key={name} style={styles.rule}>
          <Words kind="heading">{name}</Words>
          <Words>{words}</Words>
        </View>
      ))}
    </>
  );
}

const styles = StyleSheet.create({
  suits: { flexDirection: 'row', justifyContent: 'space-between' },
  suit: { alignItems: 'center', gap: space.xs },
  rule: { gap: space.xs },
});
