import type { ReactNode } from 'react';
import { ScrollView, StyleSheet, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { space } from '@/constants/theme';
import { useTheme } from '@/hooks/use-theme';

/** A scrolling page, with what to do next always in reach at the bottom. */
export function Screen({ children, footer, top }: { children: ReactNode; footer?: ReactNode; top?: boolean }) {
  const theme = useTheme();
  const insets = useSafeAreaInsets();
  const bottom = Math.max(insets.bottom, space.l);
  return (
    <View style={[styles.fill, { backgroundColor: theme.ground }]}>
      <ScrollView
        contentInsetAdjustmentBehavior="never"
        keyboardShouldPersistTaps="handled"
        automaticallyAdjustKeyboardInsets
        contentContainerStyle={[
          styles.page,
          { paddingTop: top ? insets.top + space.m : space.s, paddingBottom: footer ? space.xl : bottom + space.l },
        ]}
      >
        {children}
      </ScrollView>
      {footer && <View style={[styles.footer, { paddingBottom: bottom }]}>{footer}</View>}
    </View>
  );
}

const styles = StyleSheet.create({
  fill: { flex: 1 },
  page: { flexGrow: 1, paddingHorizontal: space.l + space.xs, gap: space.xl },
  footer: { paddingHorizontal: space.l + space.xs, paddingTop: space.m, gap: space.m },
});
