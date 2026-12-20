import { useFocusEffect, useRouter } from 'expo-router';
import { useCallback, useState } from 'react';
import { Alert, StyleSheet, View } from 'react-native';

import { Button } from '@/components/button';
import { Choice } from '@/components/choice';
import { Screen } from '@/components/screen';
import { Suit } from '@/components/suit';
import { Words } from '@/components/words';
import { DISPLAY_FONT, space } from '@/constants/theme';
import { LEVELS } from '@/core/bots.ts';
import type { SavedTable } from '@/core/table.ts';
import { LEVEL_WORDS } from '@/core/wording.ts';
import { useTheme } from '@/hooks/use-theme';
import { leaveTable, savedTable, startTable } from '@/state/current-table';
import { changeSettings, useSettings } from '@/state/settings';

const LEVEL_OPTIONS = LEVELS.map((value) => ({ value, label: LEVEL_WORDS[value].name }));

export default function Home() {
  const router = useRouter();
  const theme = useTheme();
  const { level } = useSettings();
  const [saved, setSaved] = useState<SavedTable | null>(null);

  useFocusEffect(
    useCallback(() => {
      leaveTable();
      setSaved(savedTable());
    }, []),
  );

  const play = () => {
    startTable([
      { kind: 'human', name: 'You' },
      { kind: 'bot', name: 'Olive', level },
      { kind: 'bot', name: 'Rex', level },
    ]);
    router.push('/game');
  };
  const askFirst = (then: () => void) => () => {
    if (!saved) return then();
    Alert.alert('Start a new match?', 'The match you left will be lost.', [
      { text: 'Keep it', style: 'cancel' },
      { text: 'Start new', style: 'destructive', onPress: then },
    ]);
  };

  return (
    <Screen top>
      <View style={styles.poster}>
        <Words
          accessibilityLabel="Ninety-Nine"
          allowFontScaling={false}
          adjustsFontSizeToFit
          numberOfLines={1}
          kind="display"
          style={styles.title}
        >
          99
        </Words>
        <View style={styles.suits} accessible accessibilityLabel="Clubs bid three, hearts two, spades one, diamonds none">
          {[3, 2, 1, 0].map((suit) => (
            <Suit key={suit} suit={suit} size={60} color={theme.ink} counted={theme.ground} />
          ))}
        </View>
        <Words>Bid with three of your cards, then win exactly that many tricks.</Words>
      </View>

      {saved && (
        <View style={styles.group}>
          <Button label="Continue your match" onPress={() => router.push('/game')} />
          <Words kind="small" tone="quiet" style={styles.centered}>
            {saved.seats.map((seat, i) => `${seat.name} ${saved.match.scores[i]}`).join(', ')}
          </Words>
        </View>
      )}

      <View style={styles.group}>
        <Choice
          label="How strong the bots are"
          options={LEVEL_OPTIONS}
          value={level}
          onChange={(value) => changeSettings({ level: value })}
        />
        <Words kind="small" tone="quiet">
          {LEVEL_WORDS[level].about}
        </Words>
        <Button label="Play two bots" onPress={askFirst(play)} plain={saved !== null} />
      </View>

      <View style={styles.group}>
        <Button label="Pass the phone" symbol="iphone" onPress={askFirst(() => router.push('/pass'))} plain />
        <Button label="How to play" symbol="questionmark.circle" onPress={() => router.push('/learn')} plain />
        <Button label="Settings" symbol="gearshape" onPress={() => router.push('/settings')} plain />
      </View>
    </Screen>
  );
}

const styles = StyleSheet.create({
  poster: { gap: space.m },
  title: { fontFamily: DISPLAY_FONT, fontSize: 208, lineHeight: 216, letterSpacing: -8, marginLeft: -8 },
  suits: { flexDirection: 'row', justifyContent: 'space-between' },
  group: { gap: space.m },
  centered: { textAlign: 'center' },
});
