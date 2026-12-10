# Projektlogg

## 2026/11/03
Idag skapade vi ett projekt på github, LaTeX-rapport på overleaf och började sätta oss in i literaturen genom att läsa rapporten av Minyu Chen. Vi hade även uppstartsmöte med Stefan och Anders. Började även kolla på på mediapipe och simpla modeller på annoterade dataset från internet

## 2026/11/04
Kollade mer på andras verk, hittade denna artikel "From static to dynamic: Adapting landmark-aware image models for facial expression recognition in videos" som fått bra resultat och kombinerar ViT och landmarks.

## 2026/11/09
Finjusterade MAE-DFER's förtränade model på på datasetet ElderReact i hopp om att få bättre resultat på äldre människor.
Arbetat med unsupervised learning och clustering. Logik för att hitta AUs, dimensionsreduktion med PCA och visualisera

## 2026/11/10
Möte med Anders för statusuppdatering. Diskuterade tillvägagångssätt och resultat än så länge: Clustering, MAE-DFER. Även tillgång till beräkningsresurser och mer data.

## 2026/11/11
Jobbade på implementering av s2d pipeline från "From static to dynamic: Adapting landmark-aware image models for facial expression recognition in videos". Smoketest visar något sämre performance än artikeln men bättre än Minyu Chen. Kan vara några buggar att reda ut. Nästa steg är att fine-tunea med ElderReact och sedan testa på vår data.
Clustering med Autoencoders och T-sne. Andra sätt för att visualisera och för att kunna spåra bilder till varje cluster.

## 2026/11/12
Lyckades få predictions på vår riktiga testdata från MAE-DFER finjusterade modell från ELderReact data samt den färdigtränade MAE-DFER. Resultat är inte superbra, stor majoritet av känslorna den fångar är "ledsen", vilket är svårt då hon har vissa ledsna tendenser utan att hon nödvändigtvis är ledsen. Vi kan även se vad modellen kollar på och det är inte alltid ansiktet, detta måste undersökas mera. Funderar även på att ta bort ett slags "medelvärde" av ansiktet, för att motverka hennes ledsna tendenser.

## 2026/11/13
Läser på mer om S2D och S4D från Chen et. al

## 2026/11/16
Körde den finjusterade MAE-DFER-modellen på på olika samplingar av testvideon, landade i att sampla 1 sekund långa videor med överlapp och på så sätt fånga alla gånger patienten ändra känsla.

## 2026/11/17
Skriver på rapport och spånar ideer med gruppen.
Läser fler artiklar för att få inspiration till modeller och för att hitta relevanta dataset. Bland annat undersöker "Meco data set". Tränade även om MAE-DFER men med yolo och med tightare inramning av ansiktet, vilket gav liten förbättring.

## 2026/11/18
Läser på om pappret MECO: A Multimodal Dataset for Emotion and Cognitive
Understanding in Older Adults.

## 2026/11/20
Skrivit lite teori och clustrat per video.

## 2026/11/23
Arbetar med de modeller vi har för att få bättre prestanda. Undersöker om vi kan använda den begränsade datamängden på ett bättre sätt. 
Hade möte med Anders angående anpassad data, han försöker få tillgång via partneruniversitetet. Kollade lite på postern som ska in på fredag.

## 2026/11/25
Jobbar vidare på att clustra MECO datan och jämföra med vår patient.

## 2026/12/01
Arbetar med rapporten och feedback från postern. 

## 2026/12/02
Justerat resultat plottar.

## 2026/12/03
Fortsatt arbete med färdigställa resultat

## 2026/12/08
Arbetat med postern.

## 2026/12/09
Poster och resultat


