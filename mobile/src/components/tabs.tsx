import { Pressable, StyleSheet, View } from 'react-native';

import { Words } from '@/components/words';
import { space, TOUCH } from '@/constants/theme';
import { useTheme } from '@/hooks/use-theme';

type Props<T extends string> = {
  options: readonly { value: T; label: string }[];
  value: T;
  onChange: (value: T) => void;
};

/** The pages of one screen, along its bottom edge. The open one has a bar over it. */
export function Tabs<T extends string>({ options, value, onChange }: Props<T>) {
  const theme = useTheme();
  return (
    <View accessibilityRole="tablist" style={styles.row}>
      {options.map((option) => {
        const on = option.value === value;
        return (
          <Pressable
            key={option.value}
            accessibilityRole="tab"
            accessibilityState={{ selected: on }}
            onPress={() => onChange(option.value)}
            style={[styles.tab, { borderColor: on ? theme.ink : theme.panel }]}
          >
            <Words kind="strong" tone={on ? 'ink' : 'quiet'} style={styles.label}>
              {option.label}
            </Words>
          </Pressable>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  row: { flexDirection: 'row' },
  tab: { flex: 1, minHeight: TOUCH, borderTopWidth: 4, paddingTop: space.s, alignItems: 'center', justifyContent: 'center' },
  label: { textAlign: 'center' },
});
