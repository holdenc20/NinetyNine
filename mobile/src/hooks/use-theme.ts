import { useColorScheme } from 'react-native';

import { themes, type Theme } from '@/constants/theme';

export const useTheme = (): Theme => themes[useColorScheme() === 'dark' ? 'dark' : 'light'];
