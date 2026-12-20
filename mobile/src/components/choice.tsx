import { Pressable, StyleSheet, View } from 'react-native';

import { Words } from '@/components/words';
import { radius, space, TOUCH } from '@/constants/theme';
import { useTheme } from '@/hooks/use-theme';

type Props<T extends string> = {
  label: string;
  options: readonly { value: T; label: string }[];
  value: T;
  onChange: (value: T) => void;
};

/** Pick one of a few. Wraps onto more lines when text is large. */
export function Choice<T extends string>({ label, options, value, onChange }: Props<T>) {
  const theme = useTheme();
  return (
    <View accessibilityRole="radiogroup" accessibilityLabel={label} style={styles.row}>
      {options.map((option) => {
        const on = option.value === value;
        return (
          <Pressable
            key={option.value}
            accessibilityRole="radio"
            accessibilityState={{ checked: on }}
            onPress={() => onChange(option.value)}
            style={[styles.option, { borderColor: theme.ink }, on && { backgroundColor: theme.ink }]}
          >
            <Words kind="small" style={[styles.text, on && { color: theme.ground }]}>
              {option.label}
            </Words>
          </Pressable>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  row: { flexDirection: 'row', flexWrap: 'wrap', gap: space.s },
  option: {
    flexGrow: 1,
    minHeight: TOUCH,
    borderWidth: 2,
    borderRadius: radius.control,
    borderCurve: 'continuous',
    paddingHorizontal: space.s,
    alignItems: 'center',
    justifyContent: 'center',
  },
  text: { fontWeight: '600' },
});
