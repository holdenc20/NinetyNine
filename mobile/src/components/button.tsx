import { SymbolView, type SFSymbol } from 'expo-symbols';
import { Pressable, StyleSheet, View } from 'react-native';

import { Words } from '@/components/words';
import { radius, space, TOUCH } from '@/constants/theme';
import { useTheme } from '@/hooks/use-theme';

type Props = { label: string; onPress: () => void; disabled?: boolean; plain?: boolean; symbol?: SFSymbol };

/** The one thing to do next is solid. Anything else is `plain`. */
export function Button({ label, onPress, disabled, plain, symbol }: Props) {
  const theme = useTheme();
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityState={{ disabled }}
      disabled={disabled}
      onPress={onPress}
      style={({ pressed }) => [
        styles.button,
        plain ? { borderColor: theme.ink, borderWidth: 2 } : { backgroundColor: disabled ? theme.panel : theme.action },
        pressed && styles.pressed,
      ]}
    >
      {symbol && <SymbolView name={symbol} size={20} tintColor={plain ? theme.ink : theme.onAction} />}
      <Words kind="strong" tone={plain ? 'ink' : disabled ? 'quiet' : 'onAction'} style={styles.label}>
        {label}
      </Words>
    </Pressable>
  );
}

/** A symbol on its own, with a full-size place to tap. */
export function IconButton({ symbol, label, onPress, disabled }: { symbol: SFSymbol; label: string; onPress: () => void; disabled?: boolean }) {
  const theme = useTheme();
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityLabel={label}
      accessibilityState={{ disabled }}
      disabled={disabled}
      onPress={onPress}
      style={({ pressed }) => [styles.icon, (pressed || disabled) && { opacity: 0.4 }]}
    >
      <View pointerEvents="none">
        <SymbolView name={symbol} size={24} tintColor={theme.ink} />
      </View>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  button: {
    minHeight: 54,
    borderRadius: radius.control,
    borderCurve: 'continuous',
    paddingHorizontal: space.l,
    paddingVertical: space.m,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: space.s,
  },
  pressed: { transform: [{ scale: 0.98 }], opacity: 0.9 },
  label: { textAlign: 'center', flexShrink: 1 },
  icon: { minWidth: TOUCH, minHeight: TOUCH, alignItems: 'center', justifyContent: 'center' },
});
