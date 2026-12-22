import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = { title: "QuantTouchstone" };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="th">
      <body>{children}</body>
    </html>
  );
}
