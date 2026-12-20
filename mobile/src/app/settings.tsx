import { StyleSheet, Switch, View } from 'react-native';

import { Choice } from '@/components/choice';
import { Screen } from '@/components/screen';
import { Words } from '@/components/words';
import { space } from '@/constants/theme';
import { useTheme } from '@/hooks/use-theme';
import { changeSettings, useSettings } from '@/state/settings';

const SPEEDS = [
  { value: 'normal', label: 'Normal' },
  { value: 'quick', label: 'Quick' },
] as const;

function Toggle({ label, about, value, onChange }: { label: string; about: string; value: boolean; onChange: (on: boolean) => void }) {
  const theme = useTheme();
  return (
    <View style={styles.toggle}>
      <View style={styles.words}>
        <Words kind="strong">{label}</Words>
        <Words kind="small" tone="quiet">
          {about}
        </Words>
      </View>
      <Switch
        accessibilityLabel={label}
        value={value}
        onValueChange={onChange}
        trackColor={{ true: theme.action, false: theme.panel }}
        thumbColor={value ? theme.onAction : undefined}
      />
    </View>
  );
}

export default function SettingsScreen() {
  const { speed, haptics, guide } = useSettings();
  return (
    <Screen>
      <View style={styles.group}>
        <Words kind="strong">Speed of play</Words>
        <Choice label="Speed of play" options={SPEEDS} value={speed} onChange={(value) => changeSettings({ speed: value })} />
      </View>
      <Toggle
        label="Guide"
        about="Says how many more tricks you need."
        value={guide}
        onChange={(value) => changeSettings({ guide: value })}
      />
      <Toggle
        label="Vibration"
        about="A small tap when you play a card."
        value={haptics}
        onChange={(value) => changeSettings({ haptics: value })}
      />
      <Words kind="small" tone="quiet">
        99 is the card game Ninety-Nine, by David Parlett. This app isn’t connected with him. Headlines are set in Dela
        Gothic One, used under the SIL Open Font License.
      </Words>
    </Screen>
  );
}

const styles = StyleSheet.create({
  group: { gap: space.m },
  toggle: { flexDirection: 'row', alignItems: 'center', gap: space.l },
  words: { flex: 1, gap: 2 },
});
