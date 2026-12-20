import { useRouter } from 'expo-router';
import { useState } from 'react';
import { StyleSheet, View } from 'react-native';

import { BidSum } from '@/components/bid-sum';
import { Button } from '@/components/button';
import { Hand } from '@/components/hand';
import { CardFace } from '@/components/playing-card';
import { Screen } from '@/components/screen';
import { Suit } from '@/components/suit';
import { Words } from '@/components/words';
import { space } from '@/constants/theme';
import { bidValue } from '@/core/cards.ts';
import { legalCards } from '@/core/game.ts';
import { useTheme } from '@/hooks/use-theme';
import { savedTable, startTable } from '@/state/current-table';
import { feel } from '@/state/feel';
import { changeSettings } from '@/state/settings';

const [DIAMONDS, SPADES, HEARTS, CLUBS] = [0, 13, 26, 39];
const [THREE, FOUR, FIVE, EIGHT, NINE, TEN, JACK, QUEEN, KING, ACE] = [1, 2, 3, 6, 7, 8, 9, 10, 11, 12];
const GOAL = 5;

type StepProps = { onDone: () => void };

function Suits() {
  const theme = useTheme();
  return (
    <>
      <Words kind="display">Your cards are your bid</Words>
      <Words>Each suit is worth the number of circles in its shape.</Words>
      <View style={styles.suits}>
        {['Diamonds', 'Spades', 'Hearts', 'Clubs'].map((name, suit) => (
          <View key={name} accessible accessibilityLabel={`${name} are worth ${suit}`} style={styles.suit}>
            <Suit suit={suit} size={68} color={theme.ink} counted={theme.ground} />
            <Words kind="heading" accessibilityRole="none" style={styles.grow}>
              {name}
            </Words>
            <Words kind="display" accessibilityRole="none">
              {suit}
            </Words>
          </View>
        ))}
      </View>
    </>
  );
}

const BID_HAND = [CLUBS + NINE, CLUBS + FOUR, HEARTS + QUEEN, SPADES + EIGHT, DIAMONDS + TEN, DIAMONDS + THREE];

function Bidding({ onDone }: StepProps) {
  const [chosen, setChosen] = useState<number[]>([]);
  const total = bidValue(chosen);
  const right = chosen.length === 3 && total === GOAL;
  const choose = (card: number) => {
    const next = chosen.includes(card) ? chosen.filter((c) => c !== card) : [...chosen, card];
    if (next.length > 3) return;
    feel.pick();
    setChosen(next);
    if (next.length === 3 && bidValue(next) === GOAL) onDone();
  };
  return (
    <>
      <Words kind="display">Set three cards aside</Words>
      <Words>
        You get 13 cards. Three go face down as your bid, and you play the other ten. Try it here: bid exactly {GOAL}.
      </Words>
      <BidSum cards={chosen} />
      <Words kind="strong" accessibilityLiveRegion="polite" style={styles.centered}>
        {right
          ? `That’s ${GOAL}. You’d aim to win five tricks.`
          : chosen.length === 3
            ? `That’s ${total}. Tap a card to take it back.`
            : 'Tap three cards.'}
      </Words>
      <Hand cards={BID_HAND} chosen={chosen} onPress={choose} />
    </>
  );
}

const LED = [HEARTS + NINE, HEARTS + KING];
const PLAY_HAND = [HEARTS + ACE, HEARTS + THREE, SPADES + FIVE, CLUBS + JACK];

function Playing({ onDone }: StepProps) {
  const theme = useTheme();
  const [played, setPlayed] = useState<number | null>(null);
  const lost = played === HEARTS + THREE;
  const play = (card: number) => {
    feel.play();
    setPlayed(card);
    if (card === HEARTS + THREE) onDone();
  };
  return (
    <>
      <Words kind="display">Win exactly that many</Words>
      <Words>
        Follow the suit that was led if you can. The highest card of that suit wins, unless someone plays a trump.
      </Words>
      <View style={styles.trump}>
        <Suit suit={1} size={26} color={theme.ink} />
        <Words kind="strong">Spades are trumps</Words>
      </View>
      <View style={styles.trick}>
        {[...LED, ...(played === null ? [] : [played])].map((card) => (
          <CardFace key={card} card={card} width={72} marked={card === (played === HEARTS + ACE ? played : LED[1])} />
        ))}
      </View>
      <Words kind="strong" accessibilityLiveRegion="polite" style={styles.centered}>
        {played === null
          ? 'You already have every trick you bid. Lose this one.'
          : lost
            ? 'The king wins, and your bid is safe.'
            : 'The ace wins, and now you’re over. Take it back and try the other heart.'}
      </Words>
      <Hand cards={PLAY_HAND.filter((c) => c !== played)} legal={lost ? [] : legalCards(PLAY_HAND, LED)} onPress={play} />
    </>
  );
}

function Scoring() {
  return (
    <>
      <Words kind="display">Hit it and score</Words>
      <Words>Every trick is worth one point. Winning exactly your bid adds a bonus, and it’s bigger when others miss.</Words>
      <View style={styles.suits}>
        {[
          ['Only you made it', '30'],
          ['Two of you made it', '20'],
          ['All three made it', '10'],
        ].map(([when, bonus]) => (
          <View key={when} accessible style={styles.suit}>
            <Words style={styles.grow}>{when}</Words>
            <Words kind="display" accessibilityRole="none">
              {bonus}
            </Words>
          </View>
        ))}
      </View>
      <Words>Bids stay secret until the hand is over. The first player to 100 wins the match.</Words>
    </>
  );
}

const STEPS = [Suits, Bidding, Playing, Scoring];
const NEEDS_DOING = [false, true, true, false];

export default function Learn() {
  const router = useRouter();
  const [step, setStep] = useState(0);
  const [done, setDone] = useState(false);
  const Step = STEPS[step];
  const last = step === STEPS.length - 1;

  const next = () => {
    setDone(false);
    setStep(step + 1);
  };
  const finish = () => {
    if (savedTable()) return router.back();
    changeSettings({ level: 'easy', guide: true });
    startTable([
      { kind: 'human', name: 'You' },
      { kind: 'bot', name: 'Olive', level: 'easy' },
      { kind: 'bot', name: 'Rex', level: 'easy' },
    ]);
    router.replace('/game');
  };

  return (
    <Screen
      key={step}
      footer={
        last ? (
          <Button label={savedTable() ? 'Done' : 'Play your first match'} onPress={finish} />
        ) : (
          <Button label={NEEDS_DOING[step] && !done ? 'Skip this step' : 'Next'} plain={NEEDS_DOING[step] && !done} onPress={next} />
        )
      }
    >
      <Step onDone={() => setDone(true)} />
    </Screen>
  );
}

const styles = StyleSheet.create({
  suits: { gap: space.l },
  suit: { flexDirection: 'row', alignItems: 'center', gap: space.l },
  grow: { flex: 1 },
  centered: { textAlign: 'center' },
  trump: { flexDirection: 'row', alignItems: 'center', gap: space.s },
  trick: { flexDirection: 'row', justifyContent: 'center', gap: space.m, minHeight: 104 },
});
