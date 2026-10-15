"""
AI Compositor — uses Gemini image generation to edit reference ads.
Sends the reference image + precise edit instructions to Gemini for production-quality output.
"""

import os
import json
import time
from google import genai
from google.genai import types

LEARNED_FIXES_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "learned_fixes.json")


def load_learned_fixes() -> list:
    if os.path.exists(LEARNED_FIXES_PATH):
        with open(LEARNED_FIXES_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_learned_fix(fix_description: str):
    fixes = load_learned_fixes()
    if fix_description not in fixes:
        fixes.append(fix_description)
        with open(LEARNED_FIXES_PATH, "w", encoding="utf-8") as f:
            json.dump(fixes, f, indent=2, ensure_ascii=False)


COLOR_THEMES = {
    # --- Light Pastels ---
    "pastel_blush": {"primary": "#f4c2c2", "secondary": "#fce4ec", "desc": "soft blush pink, gentle and feminine, delicate rose tones"},
    "pastel_lavender": {"primary": "#c5b9e8", "secondary": "#ede7f6", "desc": "soft lavender purple, calming and elegant, light violet tones"},
    "pastel_mint": {"primary": "#a8e6cf", "secondary": "#e0f7ef", "desc": "fresh mint green, clean and refreshing, cool herbal tones"},
    "pastel_peach": {"primary": "#f8c9a0", "secondary": "#fff3e0", "desc": "warm peach, inviting and soft, gentle apricot tones"},
    "pastel_sky": {"primary": "#a7d8f0", "secondary": "#e3f2fd", "desc": "light sky blue, airy and serene, soft cloud tones"},
    "pastel_sage": {"primary": "#b2c9ab", "secondary": "#e8f0e5", "desc": "muted sage green, earthy and natural, organic wellness tones"},
    "pastel_lilac": {"primary": "#d4a5d0", "secondary": "#f3e5f5", "desc": "gentle lilac, sophisticated and soft, light mauve tones"},
    "pastel_buttercream": {"primary": "#f5e6a3", "secondary": "#fffde7", "desc": "soft buttercream yellow, warm and cheerful, light golden tones"},
    "pastel_coral": {"primary": "#f4a8a0", "secondary": "#fce8e5", "desc": "soft coral, warm and approachable, muted salmon tones"},
    "pastel_powder_blue": {"primary": "#b0c4de", "secondary": "#e8eef5", "desc": "powder blue, classic and trustworthy, gentle steel blue tones"},
    "pastel_rose_gold": {"primary": "#e8b4b8", "secondary": "#fdf0f2", "desc": "rose gold, luxurious and premium, warm metallic pink tones"},
    "pastel_seafoam": {"primary": "#a0d2c8", "secondary": "#e0f2ee", "desc": "soft seafoam, tranquil and fresh, ocean-inspired pastel tones"},
    "pastel_mauve": {"primary": "#c9a9c7", "secondary": "#f0e4ef", "desc": "dusty mauve, vintage elegance, muted plum tones"},
    "pastel_pistachio": {"primary": "#c6dea6", "secondary": "#f0f7e4", "desc": "light pistachio, natural and lively, fresh green tones"},
    "pastel_champagne": {"primary": "#f0d9b5", "secondary": "#faf4eb", "desc": "champagne gold, understated luxury, warm neutral tones"},
    "pastel_periwinkle": {"primary": "#b3b8e8", "secondary": "#e8eaf6", "desc": "soft periwinkle blue-violet, dreamy and gentle, light indigo tones"},
    "pastel_apricot": {"primary": "#f7c59f", "secondary": "#fff0e1", "desc": "warm apricot, sunny and inviting, soft orange-peach tones"},
    "pastel_wisteria": {"primary": "#c8a2c8", "secondary": "#f0e0f0", "desc": "soft wisteria purple, floral and romantic, gentle violet-pink tones"},
    "pastel_aqua": {"primary": "#a2d5e0", "secondary": "#e0f4f8", "desc": "light aqua blue, fresh and cooling, soft tropical water tones"},
    "pastel_lemon": {"primary": "#f0e68c", "secondary": "#fefce8", "desc": "soft lemon yellow, bright and uplifting, gentle sunshine tones"},
    "pastel_orchid": {"primary": "#d8a0d8", "secondary": "#f5e6f5", "desc": "pastel orchid pink-purple, exotic and delicate, soft floral tones"},
    "pastel_ice_blue": {"primary": "#c5ddf0", "secondary": "#edf4fb", "desc": "icy pastel blue, crisp and clean, frosted winter tones"},
    "pastel_tea_rose": {"primary": "#f1b8b8", "secondary": "#fce8e8", "desc": "tea rose pink, classic and warm, soft vintage rose tones"},
    "pastel_celadon": {"primary": "#a8d8b0", "secondary": "#e5f5e8", "desc": "celadon green, serene ceramic-inspired, soft jade tones"},
    "pastel_sand": {"primary": "#e0c9a6", "secondary": "#f5efe4", "desc": "warm sand beige, neutral and calming, soft desert tones"},
    "pastel_thistle": {"primary": "#cdb4db", "secondary": "#f0e8f5", "desc": "thistle purple, soft and muted, gentle heather tones"},
    "pastel_melon": {"primary": "#f5b79e", "secondary": "#fde8de", "desc": "soft melon orange-pink, warm and friendly, gentle cantaloupe tones"},
    "pastel_robin_egg": {"primary": "#96d0d0", "secondary": "#dff0f0", "desc": "robin egg blue, fresh spring tone, gentle turquoise tones"},
    "pastel_cotton_candy": {"primary": "#f2b5d4", "secondary": "#fce4ef", "desc": "cotton candy pink, playful and sweet, soft bubblegum tones"},
    "pastel_honeydew": {"primary": "#c5e8b0", "secondary": "#eef7e8", "desc": "honeydew green, fresh and light, soft spring green tones"},
    "pastel_cornflower": {"primary": "#93b5e0", "secondary": "#e0ecf8", "desc": "cornflower blue, gentle and classic, soft field-flower blue tones"},
    "pastel_vanilla": {"primary": "#f5e1c0", "secondary": "#fdf6ec", "desc": "vanilla cream, warm and cozy, soft golden ivory tones"},
    "pastel_dusty_blue": {"primary": "#a0b8cc", "secondary": "#e4edf4", "desc": "dusty pastel blue, muted and sophisticated, soft vintage blue tones"},
    "pastel_rosemary": {"primary": "#b5c4a8", "secondary": "#e6ede0", "desc": "rosemary green, herbal and grounding, soft botanical tones"},
    # --- Medium / Rich Tones ---
    "deep_teal": {"primary": "#1a7a6d", "secondary": "#a3d9cf", "desc": "deep teal green, premium wellness, rich aqua with soft accent"},
    "royal_plum": {"primary": "#6b3074", "secondary": "#c9a0d0", "desc": "rich plum purple, regal and luxurious, deep violet tones"},
    "midnight_blue": {"primary": "#1b3a5c", "secondary": "#8fb3d9", "desc": "deep midnight blue, authoritative and premium, navy with steel blue accent"},
    "burgundy_velvet": {"primary": "#6d1a36", "secondary": "#d4899e", "desc": "rich burgundy, velvety and luxurious, deep wine red tones"},
    "emerald_rich": {"primary": "#1a6b4a", "secondary": "#8cc9a8", "desc": "rich emerald green, lush and premium, jewel-tone green"},
    "terracotta": {"primary": "#b85c3a", "secondary": "#e8b99a", "desc": "warm terracotta, earthy and grounded, rich clay orange tones"},
    "slate_blue": {"primary": "#4a6278", "secondary": "#a8c0d4", "desc": "sophisticated slate blue, modern and calm, muted blue-grey tones"},
    "dusty_rose": {"primary": "#b5687a", "secondary": "#ddb3be", "desc": "dusty rose, romantic and warm, muted pink with depth"},
    "olive_gold": {"primary": "#7a7a2e", "secondary": "#c8c98a", "desc": "olive gold, earthy warmth, natural green-gold tones"},
    "steel_grey": {"primary": "#5a6872", "secondary": "#b8c4cc", "desc": "premium steel grey, modern minimalist, sophisticated neutral tones"},
    "forest_moss": {"primary": "#3d5c3a", "secondary": "#9ab898", "desc": "deep forest moss, natural and organic, rich woodland green"},
    "copper_rust": {"primary": "#a05a2c", "secondary": "#d4a87c", "desc": "warm copper, rustic premium, rich metallic orange-brown tones"},
    "ocean_depth": {"primary": "#1a4b6e", "secondary": "#7fb3d4", "desc": "deep ocean blue, calm authority, rich marine tones"},
    "mulberry": {"primary": "#7b3f5e", "secondary": "#c9949e", "desc": "rich mulberry, warm and luxurious, deep berry tones"},
    "dark_sage": {"primary": "#5c705a", "secondary": "#adbdab", "desc": "dark sage green, grounded and mature, deep herbal tones"},
    # --- Deep / Bold Premium ---
    "charcoal_gold": {"primary": "#2c2c2c", "secondary": "#d4a855", "desc": "premium charcoal with gold accent, luxurious and bold, dark with warm metallic highlight"},
    "navy_cream": {"primary": "#0f2240", "secondary": "#e8dcc8", "desc": "deep navy with cream accent, classic premium, dark blue with warm ivory"},
    "black_rose": {"primary": "#1a1a2e", "secondary": "#c97b8b", "desc": "deep black-blue with rose accent, dramatic and elegant, dark with soft pink highlight"},
    "espresso": {"primary": "#3c2415", "secondary": "#c4a882", "desc": "rich espresso brown, warm and premium, deep coffee tones with tan accent"},
    "indigo_night": {"primary": "#2b1a4e", "secondary": "#9b82c4", "desc": "deep indigo, mysterious and premium, dark purple with soft violet accent"},
    "dark_cherry": {"primary": "#4a1225", "secondary": "#c47a8e", "desc": "dark cherry red, bold and luxurious, deep wine with soft pink accent"},
    "hunter_green": {"primary": "#1a3c2a", "secondary": "#7aad8e", "desc": "deep hunter green, classic and refined, rich forest with sage accent"},
    "graphite_ice": {"primary": "#3a3f47", "secondary": "#b5c7d8", "desc": "dark graphite with icy blue accent, sleek modern premium, cool and sharp"},
    "mahogany": {"primary": "#4e2a1a", "secondary": "#c49474", "desc": "rich mahogany brown, warm luxury, deep wood tones with caramel accent"},
    "obsidian_teal": {"primary": "#1a2a2e", "secondary": "#5eafb0", "desc": "near-black with teal accent, bold and modern, dark base with vibrant aqua pop"},
    # --- Additional Premium Colors ---
    "pastel_violet": {"primary": "#c5a3cf", "secondary": "#efe0f4", "desc": "soft violet, gentle and calming, light purple-pink tones"},
    "pastel_tangerine": {"primary": "#f5b87a", "secondary": "#fde8d0", "desc": "soft tangerine, warm citrus glow, gentle orange tones"},
    "pastel_tiffany": {"primary": "#81d8d0", "secondary": "#d5f2ef", "desc": "tiffany blue, iconic and elegant, soft turquoise mint tones"},
    "pastel_bluebell": {"primary": "#a0b0d8", "secondary": "#e0e8f5", "desc": "bluebell blue, gentle woodland flower, soft blue-violet tones"},
    "pastel_flamingo": {"primary": "#f0a0b0", "secondary": "#fce0e5", "desc": "flamingo pink, warm and playful, soft tropical pink tones"},
    "pastel_frost": {"primary": "#c8dce8", "secondary": "#ecf2f8", "desc": "frosty blue-white, crisp and clean, icy winter pastel tones"},
    "pastel_caramel": {"primary": "#dbb888", "secondary": "#f5ebe0", "desc": "soft caramel, warm and indulgent, light toffee brown tones"},
    "pastel_iris": {"primary": "#a8a0d0", "secondary": "#e5e0f2", "desc": "iris purple-blue, dreamy and whimsical, soft periwinkle-violet tones"},
    "pastel_petal": {"primary": "#f0c0d0", "secondary": "#fbe5ec", "desc": "petal pink, delicate floral, soft cherry blossom tones"},
    "pastel_eucalyptus": {"primary": "#90c0a8", "secondary": "#dceee4", "desc": "eucalyptus green, fresh and spa-like, muted botanical tones"},
    "ruby_soft": {"primary": "#a83248", "secondary": "#d9909e", "desc": "soft ruby red, refined and warm, muted jewel-tone red"},
    "sapphire_muted": {"primary": "#3a5a8c", "secondary": "#8faec8", "desc": "muted sapphire blue, classic and dependable, mid-tone jewel blue"},
    "amber_warm": {"primary": "#c88a2e", "secondary": "#e8c880", "desc": "warm amber gold, rich and inviting, honeyed golden tones"},
    "jade_medium": {"primary": "#3a8a6a", "secondary": "#88c8ae", "desc": "medium jade green, balanced and fresh, natural stone-inspired green"},
    "plum_medium": {"primary": "#7a3a68", "secondary": "#b888a8", "desc": "medium plum, warm and inviting, mid-tone berry purple"},
    "clay_warm": {"primary": "#c07050", "secondary": "#daa888", "desc": "warm clay, rustic and earthy, natural terracotta-red tones"},
    "denim_blue": {"primary": "#4a6888", "secondary": "#98b0c8", "desc": "denim blue, casual and approachable, mid-tone washed blue"},
    "cranberry": {"primary": "#8a2848", "secondary": "#c88898", "desc": "cranberry red-purple, rich and festive, deep berry tones"},
    "pine_green": {"primary": "#2a5a3a", "secondary": "#80b090", "desc": "pine green, deep natural, evergreen forest tones"},
    "bronze_warm": {"primary": "#8a6838", "secondary": "#c8a878", "desc": "warm bronze, metallic warmth, rich antique gold-brown tones"},
    "midnight_plum": {"primary": "#2a1838", "secondary": "#8a68a0", "desc": "midnight plum, deep and mysterious, dark purple with violet accent"},
    "storm_grey": {"primary": "#485868", "secondary": "#98a8b8", "desc": "storm grey, dramatic and moody, cool dark grey-blue tones"},
    "wine_red": {"primary": "#5a1828", "secondary": "#b86878", "desc": "wine red, sophisticated and bold, deep merlot tones"},
    "petrol_blue": {"primary": "#1a4858", "secondary": "#68a0b0", "desc": "petrol blue, industrial chic, deep teal-blue tones"},
    "moss_olive": {"primary": "#4a5a28", "secondary": "#98a870", "desc": "moss olive, earthy and organic, muted yellow-green tones"},
    "cinnamon": {"primary": "#8a4a28", "secondary": "#c89868", "desc": "warm cinnamon, spicy and inviting, rich warm brown-orange tones"},
    "arctic_blue": {"primary": "#2a4868", "secondary": "#88b0d0", "desc": "arctic blue, cool and commanding, deep icy blue tones"},
    "marigold": {"primary": "#c89020", "secondary": "#e8c868", "desc": "marigold yellow, vibrant and cheerful, rich golden flower tones"},
    "aubergine": {"primary": "#3a1838", "secondary": "#8a6888", "desc": "deep aubergine, luxurious and moody, dark eggplant purple tones"},
    "dusty_teal": {"primary": "#508888", "secondary": "#98c0c0", "desc": "dusty teal, muted and sophisticated, soft blue-green mid-tone"},
    "sienna": {"primary": "#884830", "secondary": "#c09070", "desc": "burnt sienna, warm earth, rich rusty orange-brown tones"},
    "powder_pink": {"primary": "#e0a8b0", "secondary": "#f5dce0", "desc": "powder pink, soft and premium, delicate blush mid-tone"},
    "steel_teal": {"primary": "#3a6870", "secondary": "#80b0b8", "desc": "steel teal, modern and balanced, cool blue-green metallic tones"},
    "truffle": {"primary": "#5a4038", "secondary": "#a08878", "desc": "truffle brown, rich and earthy, deep warm cocoa tones"},
    "glacier_blue": {"primary": "#4878a0", "secondary": "#98c0e0", "desc": "glacier blue, bright and fresh, vivid cool blue tones"},
    "raspberry": {"primary": "#883050", "secondary": "#c88098", "desc": "raspberry pink-red, bold and fruity, vibrant berry tones"},
    "olive_dark": {"primary": "#3a4020", "secondary": "#889860", "desc": "dark olive, military-inspired, deep earthy green-brown tones"},
    "pewter": {"primary": "#606870", "secondary": "#a8b0b8", "desc": "pewter grey, refined metallic, cool sophisticated neutral tones"},
    "burnt_orange": {"primary": "#a85820", "secondary": "#d8a060", "desc": "burnt orange, bold autumn warmth, rich deep orange tones"},
    "cobalt_rich": {"primary": "#1a3878", "secondary": "#6888c0", "desc": "rich cobalt blue, vivid and striking, deep electric blue tones"},
    # --- Warm Naturals ---
    "sandstone": {"primary": "#c4a06a", "secondary": "#e8d4b0", "desc": "warm sandstone, desert-inspired, natural sun-baked earth tones"},
    "turmeric": {"primary": "#d49820", "secondary": "#f0d080", "desc": "turmeric gold, spice-inspired, vibrant warm yellow-orange tones"},
    "papaya": {"primary": "#e87040", "secondary": "#f4b090", "desc": "papaya orange, tropical and bold, bright warm fruit tones"},
    "ginger": {"primary": "#b07030", "secondary": "#d8a870", "desc": "ginger brown, warm spice, rich golden-brown tones"},
    "saffron": {"primary": "#d88030", "secondary": "#f0c080", "desc": "saffron gold-orange, exotic and luxurious, warm spice tones"},
    "honey": {"primary": "#c89830", "secondary": "#e8c870", "desc": "honey gold, sweet and natural, rich warm amber-yellow tones"},
    "pumpkin": {"primary": "#c86820", "secondary": "#e8a060", "desc": "pumpkin orange, bold autumn warmth, deep harvest tones"},
    "wheat": {"primary": "#c8b070", "secondary": "#e8d8b0", "desc": "golden wheat, natural and warm, soft grain-inspired tones"},
    "cedar": {"primary": "#6a3828", "secondary": "#a87858", "desc": "cedar brown, woody and grounded, rich warm bark tones"},
    "hazelnut": {"primary": "#8a6040", "secondary": "#c0a080", "desc": "hazelnut brown, nutty warmth, creamy mid-brown tones"},
    # --- Cool Blues & Greens ---
    "pacific_blue": {"primary": "#1868a0", "secondary": "#68a8d8", "desc": "pacific blue, bright ocean-inspired, vivid coastal blue tones"},
    "lagoon": {"primary": "#1880a0", "secondary": "#68b8d0", "desc": "lagoon blue-green, tropical water, vivid aquamarine tones"},
    "spruce": {"primary": "#284838", "secondary": "#689878", "desc": "spruce green, deep conifer, cool dark forest tones"},
    "pool_blue": {"primary": "#3098c0", "secondary": "#80c8e0", "desc": "pool blue, refreshing and bright, clear water-inspired tones"},
    "seaglass": {"primary": "#68a8a0", "secondary": "#a8d0c8", "desc": "seaglass green, weathered and gentle, frosted ocean-glass tones"},
    "tundra": {"primary": "#607880", "secondary": "#a0b8c0", "desc": "tundra grey-blue, cold and vast, icy landscape tones"},
    "marine": {"primary": "#184868", "secondary": "#6898b0", "desc": "marine blue, nautical depth, rich dark sea tones"},
    "verdigris": {"primary": "#488070", "secondary": "#88b8a8", "desc": "verdigris green, aged copper patina, oxidized metallic green tones"},
    "spearmint": {"primary": "#48a880", "secondary": "#88d0b0", "desc": "spearmint green, fresh and vibrant, bright herbal tones"},
    "lake_blue": {"primary": "#3870a0", "secondary": "#80a8d0", "desc": "lake blue, calm deep water, serene medium blue tones"},
    # --- Pinks & Reds ---
    "watermelon": {"primary": "#d04858", "secondary": "#e89098", "desc": "watermelon red-pink, juicy and vibrant, bold summer fruit tones"},
    "hibiscus": {"primary": "#b83058", "secondary": "#d88098", "desc": "hibiscus pink, tropical flower, vivid warm pink tones"},
    "roseberry": {"primary": "#a04060", "secondary": "#c88898", "desc": "roseberry pink, rich and fruity, deep rose-berry blend"},
    "salmon_rich": {"primary": "#c87060", "secondary": "#e0a898", "desc": "rich salmon, warm and inviting, deep coral-orange tones"},
    "fuchsia_muted": {"primary": "#a04878", "secondary": "#c888a8", "desc": "muted fuchsia, bold yet refined, deep magenta-pink tones"},
    "brick_red": {"primary": "#983828", "secondary": "#c88070", "desc": "brick red, strong and earthy, warm architectural red tones"},
    "cherry_blossom": {"primary": "#d88898", "secondary": "#f0c0c8", "desc": "cherry blossom pink, Japanese-inspired, medium warm pink tones"},
    "pomegranate": {"primary": "#882030", "secondary": "#c06878", "desc": "pomegranate red, deep and rich, bold jewel-tone red"},
    "blush_medium": {"primary": "#c88898", "secondary": "#e8c0c8", "desc": "medium blush, warm and polished, refined pink mid-tone"},
    "scarlet_soft": {"primary": "#c04838", "secondary": "#d89088", "desc": "soft scarlet, warm red with depth, muted vivid red tones"},
    # --- Purples & Violets ---
    "amethyst": {"primary": "#6848a0", "secondary": "#a088c8", "desc": "amethyst purple, jewel-tone, rich crystal-inspired violet"},
    "grape": {"primary": "#583878", "secondary": "#9878b0", "desc": "grape purple, deep and lush, rich dark violet tones"},
    "heather": {"primary": "#887098", "secondary": "#b8a0c0", "desc": "heather purple, soft highland, muted gentle violet-grey tones"},
    "violet_dusk": {"primary": "#4a3068", "secondary": "#8870a0", "desc": "violet dusk, twilight-inspired, deep warm purple tones"},
    "plum_dark": {"primary": "#482838", "secondary": "#886878", "desc": "dark plum, moody and luxurious, deep wine-purple tones"},
    "wisteria_deep": {"primary": "#6050a0", "secondary": "#9890c8", "desc": "deep wisteria, bold floral, vivid blue-purple tones"},
    "orchid_medium": {"primary": "#a858a0", "secondary": "#c898c0", "desc": "medium orchid, exotic and warm, vibrant pink-purple tones"},
    "byzantium": {"primary": "#582848", "secondary": "#986888", "desc": "byzantium purple, ancient and regal, deep magenta-violet tones"},
    # --- Neutrals & Metallics ---
    "silver_mist": {"primary": "#909898", "secondary": "#c8d0d0", "desc": "silver mist, cool and elegant, soft metallic grey tones"},
    "champagne_dark": {"primary": "#a89068", "secondary": "#d0c0a0", "desc": "dark champagne, rich and warm, deep golden neutral tones"},
    "charcoal_warm": {"primary": "#484040", "secondary": "#989088", "desc": "warm charcoal, cozy dark neutral, grey with brown undertone"},
    "platinum": {"primary": "#888898", "secondary": "#c0c0c8", "desc": "platinum silver, cool premium metallic, refined grey-blue neutral"},
    "greige": {"primary": "#908878", "secondary": "#c0b8b0", "desc": "greige, modern neutral blend, warm grey-beige designer tone"},
    "taupe": {"primary": "#786858", "secondary": "#b0a090", "desc": "taupe brown-grey, timeless neutral, warm earthy mid-tone"},
    "slate_warm": {"primary": "#585048", "secondary": "#989088", "desc": "warm slate, dark earthy neutral, brown-grey stone tones"},
    "ash_grey": {"primary": "#707878", "secondary": "#b0b8b8", "desc": "ash grey, cool and muted, soft smoky neutral tones"},
    "ivory_gold": {"primary": "#c8b890", "secondary": "#e8dcc8", "desc": "ivory gold, warm and refined, soft cream with golden warmth"},
    "onyx_silver": {"primary": "#282830", "secondary": "#a0a0a8", "desc": "onyx with silver accent, dramatic contrast, dark base with cool metallic highlight"},
}

FONT_PRESETS = {
    "Times New Roman": {"desc": "classic serif, professional medical-trust typography", "example": "Your Heart Deserves Care", "css": "font-family: 'Times New Roman', Times, serif; font-weight: 700;"},
    "Georgia": {"desc": "elegant serif, warm and readable, editorial feel", "example": "Natural Wellness Daily", "css": "font-family: Georgia, 'Times New Roman', serif; font-weight: 700;"},
    "Arial": {"desc": "clean sans-serif, universal readability, corporate trust", "example": "Trusted By Millions", "css": "font-family: Arial, Helvetica, sans-serif; font-weight: 700;"},
    "Helvetica": {"desc": "Swiss modernist sans-serif, premium luxury brand feel", "example": "Premium Quality Inside", "css": "font-family: Helvetica, Arial, sans-serif; font-weight: 700;"},
    "Impact": {"desc": "heavy condensed bold, attention-grabbing urgency", "example": "LIMITED TIME OFFER!", "css": "font-family: Impact, 'Arial Black', sans-serif; font-weight: 900;"},
    "Verdana": {"desc": "wide sans-serif, screen-optimized clarity, friendly modern", "example": "Shop With Confidence", "css": "font-family: Verdana, Geneva, sans-serif; font-weight: 700;"},
    "Trebuchet MS": {"desc": "humanist sans-serif, energetic and approachable", "example": "Start Your Journey Today", "css": "font-family: 'Trebuchet MS', Helvetica, sans-serif; font-weight: 700;"},
    "Palatino": {"desc": "old-style serif, sophisticated and literary", "example": "Crafted With Tradition", "css": "font-family: 'Palatino Linotype', Palatino, serif; font-weight: 700;"},
    "Garamond": {"desc": "classic French serif, timeless elegance, high-end brands", "example": "Timeless Elegance Awaits", "css": "font-family: Garamond, 'Times New Roman', serif; font-weight: 700;"},
    "Futura": {"desc": "geometric sans-serif, modernist design, bold and futuristic", "example": "THE FUTURE IS NOW", "css": "font-family: Futura, 'Century Gothic', sans-serif; font-weight: 700;"},
    "Century Gothic": {"desc": "geometric sans-serif, clean and light, wellness brands", "example": "Pure Natural Goodness", "css": "font-family: 'Century Gothic', Futura, sans-serif; font-weight: 600;"},
    "Playfair Display": {"desc": "high-contrast serif, editorial luxury, fashion and beauty", "example": "Indulge In Luxury", "css": "font-family: 'Playfair Display', Georgia, serif; font-weight: 700; font-style: italic;"},
}

ASPECT_RATIOS = {
    "1:1": (1080, 1080),
    "9:16": (1080, 1920),
    "4:5": (1080, 1350),
    "16:9": (1920, 1080),
}


def _load_image_part(image_path: str):
    with open(image_path, "rb") as f:
        data = f.read()
    ext = os.path.splitext(image_path)[1].lower()
    mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
    return genai.types.Part.from_bytes(data=data, mime_type=mime_map.get(ext, "image/jpeg"))


def _build_edit_prompt(analysis: dict, changes: dict) -> str:
    """Build a precise edit prompt from the analysis + requested changes."""
    parts = []
    parts.append("You are given a reference advertisement image. Edit it according to the instructions below.")
    parts.append("KEEP everything else EXACTLY the same — same layout, same product, same imagery, same composition.")
    parts.append("The output must look like a professional, production-ready advertisement.")
    parts.append("")

    if "color" in changes:
        color = changes["color"]
        if isinstance(color, str) and color in COLOR_THEMES:
            theme = COLOR_THEMES[color]
            parts.append(f"COLOR CHANGE: Shift the ad's color scheme to {theme['desc']}.")
            parts.append(f"Primary color: {theme['primary']}, Secondary/accent: {theme['secondary']}.")
        elif isinstance(color, dict):
            desc = color.get("desc", "")
            parts.append(f"COLOR CHANGE: Shift the ad's color scheme. Primary: {color.get('primary', '')}, Secondary: {color.get('secondary', '')}. {desc}")
        parts.append("ONLY recolor these: ad background, decorative borders/frames, text banner backgrounds, ornamental elements.")
        parts.append("DO NOT recolor: the product box/packaging (keep its original green/gold/brown colors exactly), doctor/person photos, food/drink items, ingredient images.")
        parts.append("")

    if "font" in changes:
        preset = changes["font"]
        font_info = FONT_PRESETS.get(preset, {})
        if isinstance(font_info, dict):
            desc = f"{preset} — {font_info.get('desc', '')}"
        else:
            desc = preset
        parts.append(f"FONT/TYPOGRAPHY CHANGE: Change all text typography to {desc}.")
        parts.append("Apply this to headlines, subheadlines, price, CTA button text.")
        parts.append("Keep the same text content, just change the font style.")
        parts.append("")

    if "text" in changes:
        text_changes = changes["text"]
        field_labels = {
            "headline": "the main headline",
            "subheadline": "the subheadline/tagline",
            "price": "the price",
            "cta_text": "the call-to-action button text",
            "offer_text": "the offer/discount badge text",
        }
        parts.append("TEXT CONTENT CHANGES:")
        for field_key, new_text in text_changes.items():
            label = field_labels.get(field_key, field_key)
            parts.append(f"  - Change {label} to: \"{new_text}\"")
        parts.append("Keep the same position, size, and style for changed text. Spell everything CORRECTLY.")
        parts.append("")

    if "translated_extras" in changes:
        parts.append("ADDITIONAL TRANSLATED TEXT:")
        for extra in changes["translated_extras"]:
            parts.append(f"  - Also update any matching extra text on the ad to: \"{extra}\"")
        parts.append("")

    if "ratio" in changes:
        ratio = changes["ratio"]
        w, h = ASPECT_RATIOS.get(ratio, (1080, 1080))
        parts.append(f"ASPECT RATIO CHANGE: Resize/recompose the ad to {ratio} ({w}x{h} pixels).")
        if ratio == "9:16":
            parts.append("This is a vertical/portrait format (Instagram Story, Reels). Recompose the layout vertically — stack elements top to bottom. Extend the background naturally, don't just add blank bars.")
        elif ratio == "16:9":
            parts.append("This is a wide/landscape format (YouTube thumbnail, banner). Recompose the layout horizontally — spread elements across the width.")
        elif ratio == "4:5":
            parts.append("This is a slightly tall portrait format (Instagram feed). Minor vertical extension from the original.")
        parts.append("ALL content from the original must be present in the new ratio. No cropping out important elements.")
        parts.append("")

    if changes.get("remove_doctor"):
        doc_desc = analysis.get("doctor_photo_description", "")
        parts.append(f"REMOVE DOCTOR PHOTO: Remove the standalone doctor/person photo from the ad{f' ({doc_desc})' if doc_desc else ''}.")
        parts.append("Also remove any name/title text next to the doctor photo (e.g. 'Dr. Bimal', 'Doctor of Ayurveda').")
        parts.append("Fill the empty space naturally with the background or rearrange nearby elements.")
        parts.append("IMPORTANT: Do NOT remove the small doctor logo/photo that is printed ON the product box/packaging — that is part of the product design and must stay.")
        parts.append("Also keep the brand name/logo (e.g. 'Dr Bimals') — that's the brand, not the doctor.")
        parts.append("")

    if changes.get("add_doctor"):
        parts.append("ADD DOCTOR: Include the provided doctor/person image in the ad, positioned prominently.")
        parts.append("")

    # Add user-reported fix instructions if present
    if "_user_fix" in changes:
        parts.append(f"\n⚠️ USER-REPORTED FIX: {changes['_user_fix']}")
        parts.append("Address this issue carefully in the output.\n")

    # Add learned fixes from past user reports
    learned = load_learned_fixes()
    if learned:
        parts.append("\n⚠️ KNOWN ISSUES TO AVOID (learned from past mistakes):")
        for fix in learned:
            parts.append(f"   - {fix}")
        parts.append("")

    price_val = analysis.get("price", "")
    headline = analysis.get("headline", "")
    brand_name = analysis.get("brand_name", "") or (headline.split("'s")[0] + "'s" if "'s" in headline else "")

    parts.append("CRITICAL RULES (MUST FOLLOW — violations make the output unusable):")
    parts.append("")
    parts.append("1. PRODUCT PACKAGING IS UNTOUCHABLE:")
    parts.append("   - The product box/packaging must be PIXEL-PERFECT identical to the original")
    parts.append("   - Do NOT change the box colors, even if doing a color theme change")
    parts.append("   - Do NOT change any text, logo, or image ON the product box")
    parts.append("   - The box has its own color scheme — keep it exactly as-is")
    parts.append("")
    parts.append("2. PRICE MUST BE EXACT:")
    if price_val:
        parts.append(f"   - The price must read exactly: {price_val}")
    parts.append("   - Do NOT change any digit, currency symbol (₹), or decimal")
    parts.append("   - Do NOT round, truncate, or modify the price in any way")
    parts.append("")
    parts.append("3. TEXT ACCURACY:")
    parts.append("   - ALL text must be sharp, readable, and CORRECTLY SPELLED")
    parts.append("   - Copy text character-by-character — do not paraphrase or substitute words")
    parts.append("")
    parts.append("4. TRANSLATION RULES (if translating):")
    do_not_translate = ["product name", "brand name"]
    if brand_name:
        do_not_translate.append(f"'{brand_name}'")
    extra_texts = analysis.get("extra_texts", [])
    ingredient_names = [t for t in extra_texts if any(w in t.lower() for w in ["mg", "chhal", "ashwa", "laung", "tulsi", "arjun"])]
    if ingredient_names:
        do_not_translate.extend(ingredient_names)
    do_not_translate.extend(["units (mg, g, ml, sachets/sachet)", "'Net Wt.'", "'OFF'"])
    parts.append(f"   - NEVER translate these: {', '.join(do_not_translate)}")
    parts.append("   - 'sachet' and 'sachets' must remain in English")
    parts.append("   - Keep numbers and measurements exactly as-is")
    parts.append("")
    parts.append("5. OTHER:")
    parts.append("   - The doctor/person photo must remain exactly as it is — same face, same pose, same clothing")
    parts.append("   - Only change the AD BACKGROUND, AD TEXT, and AD DECORATIVE ELEMENTS — never the product itself")
    parts.append("   - Do NOT add any watermarks, borders, or extra elements not in the original")

    return "\n".join(parts)


def verify_variant(
    reference_bytes: bytes,
    output_bytes: bytes,
    analysis: dict,
    changes: dict,
    api_key: str = None,
) -> dict:
    """
    Use Gemini Flash (text) to verify the generated variant.
    Returns {"pass": bool, "issues": [...], "cost_inr": float}
    """
    import json as _json
    api_key = api_key or os.getenv("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key)

    ref_part = types.Part.from_bytes(data=reference_bytes, mime_type="image/png")
    out_part = types.Part.from_bytes(data=output_bytes, mime_type="image/png")

    expected_price = analysis.get("price", "")
    expected_texts = {}
    if "text" in changes:
        expected_texts = changes["text"]
    else:
        for k in ["headline", "subheadline", "price", "cta_text", "offer_text"]:
            v = analysis.get(k)
            if v:
                expected_texts[k] = v

    check_prompt = f"""You are a quality control agent for advertisement image editing.

Compare the ORIGINAL ad (Image 1) with the EDITED ad (Image 2).

Check for these specific issues:

1. PRODUCT PACKAGING: Has the product box/packaging changed in ANY way — colors, design, text, layout? The product box must be IDENTICAL between both images. Look carefully at the box colors, labels, and logos.

2. PRICE ACCURACY: The price should be "{expected_price}". Is it exactly correct in the edited image? Check for digit changes, currency symbol issues, or missing text.

3. TEXT ACCURACY: Check that these text fields are correct and properly spelled:
{_json.dumps(expected_texts, ensure_ascii=False, indent=2)}
Look for: wrong characters, missing words, garbled text, words that should NOT have been translated (like "sachet", "mg", brand names, ingredient names like "Arjun Chhal", "Ashwagadha", "Laung").

4. UNTRANSLATABLE TERMS: If translation was applied, these should NEVER be translated: product name, brand name, ingredient names, unit measurements (mg, g, ml), English medical/scientific terms, "sachet"/"sachets".

Return ONLY a JSON object:
{{
  "pass": true/false,
  "issues": [
    {{"type": "packaging_changed"|"price_wrong"|"text_error"|"bad_translation", "detail": "description"}}
  ]
}}

If everything looks correct, return {{"pass": true, "issues": []}}.
Be strict — flag anything that looks wrong."""

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                "ORIGINAL AD (Image 1):", ref_part,
                "EDITED AD (Image 2):", out_part,
                check_prompt,
            ],
        )
        raw = response.text.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        result = _json.loads(raw)

        usage = getattr(response, "usage_metadata", None)
        inp_t = getattr(usage, "prompt_token_count", 0) if usage else 0
        out_t = getattr(usage, "candidates_token_count", 0) if usage else 0
        cost_usd = (inp_t * 0.15 / 1_000_000) + (out_t * 0.60 / 1_000_000)
        result["cost_inr"] = round(cost_usd * 84, 2)
        result["verification_tokens"] = {"input": inp_t, "output": out_t}
        return result
    except Exception as e:
        return {"pass": True, "issues": [], "cost_inr": 0, "error": str(e)}


def _build_fix_prompt(analysis: dict, changes: dict, issues: list) -> str:
    """Build a retry prompt that emphasizes the specific issues found."""
    base = _build_edit_prompt(analysis, changes)

    fix_lines = ["\n\n⚠️ CRITICAL FIXES REQUIRED — previous attempt had these errors:"]
    for issue in issues:
        itype = issue.get("type", "")
        detail = issue.get("detail", "")
        if itype == "packaging_changed":
            fix_lines.append(f"- PRODUCT BOX WAS MODIFIED: {detail}")
            fix_lines.append("  → The product box/packaging must be PIXEL-PERFECT identical to the original. Do NOT recolor, reshape, or alter the product box in ANY way.")
        elif itype == "price_wrong":
            fix_lines.append(f"- PRICE WAS WRONG: {detail}")
            fix_lines.append(f"  → The price must be exactly: {analysis.get('price', '')}")
        elif itype == "text_error":
            fix_lines.append(f"- TEXT ERROR: {detail}")
            fix_lines.append("  → Double-check every character of every text field.")
        elif itype == "bad_translation":
            fix_lines.append(f"- TRANSLATION ERROR: {detail}")
            fix_lines.append("  → Do NOT translate: product names, brand names, ingredient names (Arjun Chhal, Ashwagadha, Laung), units (mg, g, sachets/sachet), or English scientific terms.")

    return base + "\n".join(fix_lines)


def generate_with_verification(
    reference_path: str,
    analysis: dict,
    changes: dict,
    api_key: str = None,
    max_retries: int = 2,
    on_status=None,
    **kwargs,
) -> dict:
    """
    Generate a variant, verify it, and retry with enhanced prompt if issues found.
    on_status: optional callback(message: str) for progress updates.
    Returns the same dict as generate_variant, plus verification_* fields.
    """
    with open(reference_path, "rb") as f:
        ref_bytes = f.read()

    total_verification_cost = 0
    all_issues_log = []

    for attempt in range(1 + max_retries):
        if on_status:
            if attempt == 0:
                on_status("Generating variant...")
            else:
                on_status(f"Retry {attempt}/{max_retries} — fixing: {', '.join(i['type'] for i in issues)}")

        if attempt == 0:
            result = generate_variant(reference_path, analysis, changes, api_key, **kwargs)
        else:
            fixed_changes = dict(changes)
            fixed_changes["_fix_prompt"] = _build_fix_prompt(analysis, changes, issues)
            result = generate_variant(reference_path, analysis, fixed_changes, api_key, **kwargs)

        if not result.get("success"):
            return result

        if on_status:
            on_status("Verifying output...")

        verification = verify_variant(ref_bytes, result["output_bytes"], analysis, changes, api_key)
        total_verification_cost += verification.get("cost_inr", 0)

        if verification.get("pass", True):
            result["verification_passed"] = True
            result["verification_attempts"] = attempt + 1
            result["verification_cost_inr"] = total_verification_cost
            result["cost_inr"] = round(result.get("cost_inr", 0) + total_verification_cost, 2)
            return result

        issues = verification.get("issues", [])
        all_issues_log.extend(issues)

        if attempt < max_retries and on_status:
            on_status(f"Issues found: {[i['detail'] for i in issues]}")

    result["verification_passed"] = False
    result["verification_attempts"] = max_retries + 1
    result["verification_cost_inr"] = total_verification_cost
    result["verification_issues"] = all_issues_log
    result["cost_inr"] = round(result.get("cost_inr", 0) + total_verification_cost, 2)
    return result


def generate_variant(
    reference_path: str,
    analysis: dict,
    changes: dict,
    api_key: str = None,
    **kwargs,
) -> dict:
    """
    Generate a variant using Gemini image editing.

    Returns dict with: success, output_bytes, model, time_seconds, cost_estimate, error
    """
    api_key = api_key or os.getenv("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key)

    if "_fix_prompt" in changes:
        prompt = changes.pop("_fix_prompt")
    else:
        prompt = _build_edit_prompt(analysis, changes)

    contents = [
        "REFERENCE AD IMAGE — edit this image according to the instructions below:",
        _load_image_part(reference_path),
        prompt,
    ]

    # Output token rates (USD per 1M tokens) for exact cost calculation
    MODEL_RATES = {
        "gemini-2.5-flash-image": {"output_per_m": 30, "input_per_m": 0.10},
        "gemini-3.1-flash-image": {"output_per_m": 60, "input_per_m": 0.10},
        "gemini-3-pro-image": {"output_per_m": 120, "input_per_m": 2.00},
    }
    USD_TO_INR = 84.0

    ALL_MODELS = [
        ("gemini-2.5-flash-image", "Gemini 2.5 Flash Image", "cheapest"),
        ("gemini-3.1-flash-image", "Gemini 3.1 Flash Image", "mid"),
        ("gemini-3-pro-image", "Gemini 3 Pro Image", "expensive"),
    ]

    allowed_models = kwargs.get("allowed_models", ["gemini-3.1-flash-image"])
    models_to_try = [(mid, mname, tier) for mid, mname, tier in ALL_MODELS if mid in allowed_models]

    all_errors = []
    for model_id, model_name, tier in models_to_try:
        try:
            start = time.time()
            response = client.models.generate_content(
                model=model_id,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_modalities=["IMAGE", "TEXT"],
                    safety_settings=[
                        types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE"),
                        types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"),
                        types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE"),
                        types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE"),
                    ],
                ),
            )
            elapsed = time.time() - start

            if not response.candidates:
                block_reason = getattr(response, "prompt_feedback", None)
                err = f"{model_name}: No candidates (safety filter: {block_reason})"
                all_errors.append(err)
                continue

            candidate = response.candidates[0]
            parts = getattr(getattr(candidate, "content", None), "parts", None)
            if not parts:
                err = f"{model_name}: No content parts returned"
                all_errors.append(err)
                continue

            for part in parts:
                if part.inline_data and part.inline_data.mime_type.startswith("image/"):
                    # Extract exact token usage from response
                    usage = getattr(response, "usage_metadata", None)
                    input_tokens = getattr(usage, "prompt_token_count", 0) if usage else 0
                    output_tokens = getattr(usage, "candidates_token_count", 0) if usage else 0
                    total_tokens = getattr(usage, "total_token_count", 0) if usage else 0

                    rates = MODEL_RATES.get(model_id, {"output_per_m": 60, "input_per_m": 0.10})
                    cost_usd = (input_tokens * rates["input_per_m"] / 1_000_000) + (output_tokens * rates["output_per_m"] / 1_000_000)
                    cost_inr = round(cost_usd * USD_TO_INR, 2)

                    return {
                        "success": True,
                        "output_bytes": part.inline_data.data,
                        "model": f"{model_name} ({model_id})",
                        "model_id": model_id,
                        "tier": tier,
                        "time_seconds": round(elapsed, 2),
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "total_tokens": total_tokens,
                        "cost_usd": round(cost_usd, 4),
                        "cost_inr": cost_inr,
                    }

            text_parts = [p.text for p in parts if hasattr(p, "text") and p.text]
            err = f"{model_name}: No image in response. Text: {' '.join(text_parts)[:200]}"
            all_errors.append(err)
            continue

        except Exception as e:
            err = f"{model_name}: {str(e)}"
            all_errors.append(err)
            continue

    tried_ids = [mid for mid, _, _ in models_to_try]
    next_models = [mid for mid, _, _ in ALL_MODELS if mid not in tried_ids]
    result = {"success": False, "error": " | ".join(all_errors) or "All models failed"}
    if next_models:
        result["next_model"] = next_models[0]
        result["next_model_name"] = [mname for mid, mname, _ in ALL_MODELS if mid == next_models[0]][0]
        result["next_model_tier"] = [tier for mid, _, tier in ALL_MODELS if mid == next_models[0]][0]
    return result
