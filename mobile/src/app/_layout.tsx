import * as Font from 'expo-font';
import { DarkTheme, DefaultTheme, Stack, ThemeProvider } from 'expo-router';
import * as SplashScreen from 'expo-splash-screen';
import { StatusBar } from 'expo-status-bar';
import { useEffect, useState } from 'react';
import { useColorScheme } from 'react-native';

import { DISPLAY_FONT } from '@/constants/theme';
import { useTheme } from '@/hooks/use-theme';
import { loadNetwork } from '@/state/network';

SplashScreen.preventAutoHideAsync();

export default function RootLayout() {
  const theme = useTheme();
  const base = useColorScheme() === 'dark' ? DarkTheme : DefaultTheme;
  const [ready, setReady] = useState(false);
  const [problem, setProblem] = useState<Error | null>(null);

  useEffect(() => {
    Promise.all([Font.loadAsync({ [DISPLAY_FONT]: require('@/assets/fonts/DelaGothicOne-Latin.ttf') }), loadNetwork()])
      .then(() => setReady(true), setProblem)
      .finally(() => SplashScreen.hideAsync());
  }, []);

  if (problem) throw problem;
  if (!ready) return null;
  const colors = {
    ...base.colors,
    background: theme.ground,
    card: theme.ground,
    text: theme.ink,
    primary: theme.action,
    border: 'transparent',
  };
  return (
    <ThemeProvider value={{ ...base, colors }}>
      <StatusBar style="auto" />
      <Stack screenOptions={{ headerShadowVisible: false, headerBackButtonDisplayMode: 'minimal' }}>
        <Stack.Screen name="index" options={{ headerShown: false, title: 'Home' }} />
        <Stack.Screen name="game" options={{ headerShown: false, gestureEnabled: false }} />
        <Stack.Screen name="pass" options={{ title: 'Pass the phone' }} />
        <Stack.Screen name="learn" options={{ title: 'How to play' }} />
        <Stack.Screen name="settings" options={{ title: 'Settings' }} />
      </Stack>
    </ThemeProvider>
  );
}
