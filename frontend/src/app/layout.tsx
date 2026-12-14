import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "NeuroHemo AI — Analyse AVC Hémorragique (Scanner CT & IRM)",
  description:
    "Station de neuro-imagerie DICOM pour la détection, segmentation, quantification volumétrique et synthèse clinique des AVC hémorragiques.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="fr" className="dark">
      <body className="min-h-screen antialiased selection:bg-sky-500/30 selection:text-sky-100">
        {children}
      </body>
    </html>
  );
}
