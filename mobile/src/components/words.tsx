import { Text, type TextProps, type TextStyle } from 'react-native';

import { DISPLAY_FONT } from '@/constants/theme';
import { useTheme } from '@/hooks/use-theme';

const KINDS = {
  /** The poster face, for a screen's one headline and for big numbers. */
  display: { fontFamily: DISPLAY_FONT, fontSize: 34, lineHeight: 42 },
  heading: { fontFamily: DISPLAY_FONT, fontSize: 22, lineHeight: 29 },
  strong: { fontSize: 17, lineHeight: 23, fontWeight: '600' },
  body: { fontSize: 17, lineHeight: 24 },
  small: { fontSize: 15, lineHeight: 20 },
} satisfies Record<string, TextStyle>;

type Props = TextProps & { kind?: keyof typeof KINDS; tone?: 'ink' | 'quiet' | 'onAction' };

export function Words({ kind = 'body', tone = 'ink', style, ...rest }: Props) {
  const theme = useTheme();
  const heading = kind === 'display' || kind === 'heading';
  return (
    <Text
      accessibilityRole={heading ? 'header' : undefined}
      // Headlines are already large; growing them fully would push the rest off.
      maxFontSizeMultiplier={heading ? 1.4 : undefined}
      {...rest}
      style={[KINDS[kind], { color: theme[tone] }, style]}
    />
  );
}
