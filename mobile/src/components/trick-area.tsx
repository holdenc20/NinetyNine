import { StyleSheet, View } from 'react-native';
import Animated, { FadeInDown, FadeInLeft, FadeInRight, FadeOut } from 'react-native-reanimated';

import { CardFace, CardPlace } from '@/components/playing-card';
import { EASE_OUT, space } from '@/constants/theme';

/** Cards come in from where their player sits: you below, the others left and right. */
const ENTER = [FadeInDown, FadeInLeft, FadeInRight].map((from) => from.duration(260).easing(EASE_OUT));
const LEAVE = FadeOut.duration(140);

type Props = {
  cards: number[];
  leader: number;
  viewer: number;
  winner?: number;
  width: number;
};

export function TrickArea({ cards, leader, viewer, winner, width }: Props) {
  // Drawn left to right as they sit: the next player, you, the last player.
  return (
    <View style={styles.row}>
      {[1, 0, 2].map((place) => {
        const seat = (viewer + place) % 3;
        const card = cards[(seat - leader + 3) % 3] as number | undefined;
        return (
          <View key={place} style={place === 0 && { marginTop: width * 0.5 }}>
            <CardPlace width={width} />
            {card !== undefined && (
              <Animated.View
                key={card}
                entering={ENTER[place]}
                exiting={LEAVE}
                style={[StyleSheet.absoluteFill, winner !== undefined && winner !== seat && styles.lost]}
              >
                <CardFace card={card} width={width} marked={winner === seat} />
              </Animated.View>
            )}
          </View>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  row: { flexDirection: 'row', justifyContent: 'center', gap: space.l },
  lost: { opacity: 0.45 },
});
