import { StyleSheet } from 'react-native';

import { Button } from '@/components/button';
import { Screen } from '@/components/screen';
import { Words } from '@/components/words';

/** Shown once, the first time the app opens. */
export function Welcome({ onLearn, onSkip }: { onLearn: () => void; onSkip: () => void }) {
  return (
    <Screen
      top
      footer={
        <>
          <Button label="Show me how to play" onPress={onLearn} />
          <Button label="Skip, I know 99" onPress={onSkip} plain />
        </>
      }
    >
      <Words kind="display" style={styles.title}>
        New to 99?
      </Words>
      <Words>
        It’s a card game where you give up three cards to make a bid, then try to win exactly that many tricks. A short
        lesson shows you how.
      </Words>
      <Words tone="quiet">You can find the lesson later under How to play.</Words>
    </Screen>
  );
}

const styles = StyleSheet.create({ title: { fontSize: 44, lineHeight: 54 } });
