import { useRouter } from 'expo-router';
import { useState } from 'react';
import { StyleSheet, TextInput, View } from 'react-native';

import { Button } from '@/components/button';
import { Choice } from '@/components/choice';
import { Screen } from '@/components/screen';
import { Words } from '@/components/words';
import { radius, space } from '@/constants/theme';
import type { Seat } from '@/core/table.ts';
import { LEVEL_WORDS } from '@/core/wording.ts';
import { useTheme } from '@/hooks/use-theme';
import { startTable } from '@/state/current-table';
import { changeSettings, useSettings } from '@/state/settings';

const COUNTS = [
  { value: '3', label: 'Three people' },
  { value: '2', label: 'Two and a bot' },
] as const;

export default function Pass() {
  const router = useRouter();
  const theme = useTheme();
  const { level, names: lastNames } = useSettings();
  const [count, setCount] = useState<'3' | '2'>('3');
  const [names, setNames] = useState(lastNames);
  const people = Number(count);

  const start = () => {
    const seats: Seat[] = [0, 1, 2].map((i) =>
      i < people
        ? { kind: 'human', name: names[i].trim() || `Player ${i + 1}` }
        : { kind: 'bot', name: 'Olive', level },
    );
    changeSettings({ names });
    startTable(seats);
    router.replace('/game');
  };

  return (
    <Screen footer={<Button label="Deal" onPress={start} />}>
      <Words>Share this phone. Your cards are covered each time it changes hands.</Words>
      <Choice label="Who is playing" options={COUNTS} value={count} onChange={setCount} />
      <View style={styles.names}>
        {names.slice(0, people).map((name, i) => (
          <TextInput
            key={i}
            accessibilityLabel={`Name of player ${i + 1}`}
            placeholder={`Player ${i + 1}`}
            placeholderTextColor={theme.quiet}
            value={name}
            onChangeText={(text) => setNames(names.map((old, j) => (j === i ? text : old)))}
            maxLength={12}
            autoCorrect={false}
            autoCapitalize="words"
            returnKeyType="done"
            selectionColor={theme.action}
            style={[styles.input, { backgroundColor: theme.panel, color: theme.ink }]}
          />
        ))}
      </View>
      {people === 2 && (
        <Words kind="small" tone="quiet">
          The bot plays at your chosen level, {LEVEL_WORDS[level].name}. Change it on the home screen.
        </Words>
      )}
    </Screen>
  );
}

const styles = StyleSheet.create({
  names: { gap: space.m },
  input: { minHeight: 54, borderRadius: radius.control, paddingHorizontal: space.l, paddingVertical: space.m, fontSize: 17 },
});
