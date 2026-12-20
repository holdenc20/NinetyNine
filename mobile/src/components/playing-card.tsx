import { memo } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import { Suit } from '@/components/suit';
import { card as colors, DISPLAY_FONT, radius } from '@/constants/theme';
import { cardWords, rankOf, RANKS, suitOf } from '@/core/cards.ts';
import { useTheme } from '@/hooks/use-theme';

export const CARD_RATIO = 1.42;

type FaceProps = { card: number; width: number; marked?: boolean };

/** A card's face: its rank over its suit, both as large as fit. */
export const CardFace = memo(function CardFace({ card, width, marked }: FaceProps) {
  const color = colors.suits[suitOf(card)];
  return (
    <View
      style={[
        styles.face,
        { width, height: width * CARD_RATIO, padding: width * 0.08 },
        marked && { borderColor: colors.mark, borderWidth: 3, padding: width * 0.08 - 3 },
      ]}
    >
      <Text allowFontScaling={false} style={[styles.rank, { color, fontSize: width * 0.44, lineHeight: width * 0.58 }]}>
        {RANKS[rankOf(card)]}
      </Text>
      <Suit suit={suitOf(card)} size={width * 0.54} color={color} />
    </View>
  );
});

/** Where a card will go. */
export function CardPlace({ width }: { width: number }) {
  const theme = useTheme();
  return <View style={{ width, height: width * CARD_RATIO, borderRadius: radius.card, backgroundColor: theme.panel }} />;
}

type CardButtonProps = FaceProps & {
  onPress: (card: number) => void;
  disabled?: boolean;
  /** Chosen for the bid, so lifted out of the hand. */
  chosen?: boolean;
  hinted?: boolean;
};

export function CardButton({ card, width, onPress, disabled, chosen, hinted }: CardButtonProps) {
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityLabel={cardWords(card) + (hinted ? ', suggested' : '')}
      accessibilityState={{ disabled, selected: chosen }}
      disabled={disabled}
      onPress={() => onPress(card)}
      style={({ pressed }) => [
        { borderRadius: radius.card },
        disabled && styles.out,
        (pressed || chosen || hinted) && { transform: [{ translateY: chosen || hinted ? -8 : -4 }] },
      ]}
    >
      <CardFace card={card} width={width} marked={chosen || hinted} />
    </Pressable>
  );
}

const styles = StyleSheet.create({
  face: {
    backgroundColor: colors.face,
    borderRadius: radius.card,
    borderCurve: 'continuous',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  rank: { fontFamily: DISPLAY_FONT, textAlign: 'center', letterSpacing: -1 },
  out: { opacity: 0.45 },
});
