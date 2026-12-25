import json
import time
import random
from pandas import DataFrame
from curl_cffi import requests as rq
from bs4 import BeautifulSoup

url = "https://api.cian.ru/search-offers/v2/search-offers-desktop/"
headers = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36",
    "Accept": "*/*",
    "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
    "Content-Type": "application/json",
}

dataset = list()
# ГЛОБАЛЬНОЕ множество для отслеживания дубликатов на протяжении ВСЕГО скрипта
global_seen_ids = set()

for page in range(1, 26):  # max_page = 25
    payload = {
        "jsonQuery": {
            "_type": "flatsale",
            "engine_version": {"type": "term", "value": 2},
            "region": {"type": "terms", "value": [4704]},
            "page": {"type": "term", "value": page}
        }
    }

    decoder = json.JSONDecoder()
    data = rq.post(url, headers=headers, json=payload, impersonate="chrome")

    # Получаем список URL-ов
    urls_to_visit = list(data.json()["data"]["qsToUris"].values())[2:]
    print(f"Страница {page}. Найдено ссылок для обхода: {len(urls_to_visit)}")

    for obj_url in urls_to_visit:
        try:
            # Небольшая задержка, чтобы не получить бан по IP
            time.sleep(random.uniform(1.0, 2.5))

            obj_data = rq.get(obj_url, headers=headers, impersonate="chrome")
            html = obj_data.content
            soup = BeautifulSoup(html, "html.parser")

            offer_data = None
            serp_offers = []

            for script in soup.find_all("script"):
                text = script.string or ""

                # Вариант 1: это карточка одного объявления
                if "window._cianConfig['frontend-offer-card']" in text and "defaultState" in text:
                    idx = text.find(".concat(")
                    if idx != -1:
                        start = text.find("[", idx)
                        if start != -1:
                            try:
                                config_list, _ = decoder.raw_decode(text, start)
                                for item in config_list:
                                    if item.get("key") == "defaultState":
                                        offer_data = item["value"]["offerData"]
                                        break
                            except json.JSONDecodeError:
                                pass
                    break

                # Вариант 2: это страница списка (SERP)
                if "window._cianConfig['frontend-serp']" in text and "initialState" in text:
                    idx = text.find(".concat(")
                    if idx != -1:
                        start = text.find("[", idx)
                        if start != -1:
                            try:
                                config_list, _ = decoder.raw_decode(text, start)
                                for item in config_list:
                                    if item.get("key") == "initialState":
                                        serp_offers = item["value"].get("results", {}).get("offers", [])
                                        break
                            except json.JSONDecodeError:
                                pass
                    break

            # Объединяем все найденные объявления в один список для обработки
            offers_to_process = []
            if offer_data:
                offers_to_process.append(offer_data)
            elif serp_offers:
                offers_to_process.extend(serp_offers)

            # Если ничего не нашли, пропускаем эту ссылку
            if not offers_to_process:
                continue

            # Обрабатываем каждое объявление
            for offer in offers_to_process:
                cian_id = offer.get("cianId")

                # ГЛАВНАЯ ЗАЩИТА ОТ ДУБЛЕЙ: проверяем глобальное множество
                if not cian_id or cian_id in global_seen_ids:
                    continue
                building = offer.get("building") or {}
                deadline = building.get("deadline") or {}
                parking = building.get("parking") or {}
                geo = offer.get("geo") or {}
                coords = geo.get("coordinates") or {}
                jk = geo.get("jk") or {}
                developer = jk.get("developer") or {}
                bargain = offer.get("bargainTerms") or {}
                user = offer.get("user") or {}

                # Разбор компонентов адреса (район, улица, дом)
                addr_map = {a.get("type"): a.get("name") for a in (geo.get("address") or [])}

                # Безопасное приведение площадей к float
                total_area = float(offer["totalArea"]) if offer.get("totalArea") else None
                living_area = float(offer["livingArea"]) if offer.get("livingArea") else None
                kitchen_area = float(offer["kitchenArea"]) if offer.get("kitchenArea") else None
                price = bargain.get("price")


                # Добавляем ID в множество, чтобы больше никогда его не обработать
                global_seen_ids.add(cian_id)

                # --- Извлечение дополнительных метрик из вложенных структур ---
                photo_features = [icon.get("type") for icon in (offer.get("photoFeatureIcons") or [])]
                quality_info = user.get("agentModerationInfo", {}).get("qualityLevelInfo", {})
                good_price = offer.get("goodPrice") or {}

                ml_features = {
                    # --- Таргет и идентификаторы ---
                    "id": cian_id,
                    "category": offer.get("category"),
                    "is_apartments": offer.get("isApartments"),

                    # --- Параметры квартиры ---
                    "rooms_count": offer.get("roomsCount"),
                    "flat_type": offer.get("flatType"),
                    "total_area": total_area,
                    "living_area": living_area,
                    "kitchen_area": kitchen_area,
                    "floor": offer.get("floorNumber"),
                    "loggias_count": offer.get("loggiasCount"),
                    "balconies_count": offer.get("balconiesCount"),
                    "separate_wcs_count": offer.get("separateWcsCount"),
                    "combined_wcs_count": offer.get("combinedWcsCount"),
                    "repair_type": offer.get("repairType"),
                    "decoration": offer.get("decoration"),
                    "windows_view_type": offer.get("windowsViewType"),

                    # !!! НОВЫЕ ПРИЗНАКИ: Мебель и гараж !!!
                    "has_furniture": offer.get("hasFurniture"),
                    "has_garage": offer.get("garage") is not None,

                    # --- Параметры дома ---
                    "floors_total": building.get("floorsCount"),
                    "build_year": building.get("buildYear") or deadline.get("year"),
                    "is_complete": deadline.get("isComplete", True),
                    "material_type": building.get("materialType"),
                    "series": building.get("series"),
                    "ceiling_height": float(building["ceilingHeight"]) if building.get("ceilingHeight") else None,
                    "parking_type": parking.get("type"),
                    "lifts_passenger": building.get("passengerLiftsCount"),
                    "lifts_cargo": building.get("cargoLiftsCount"),
                    "has_garbage_chute": building.get("hasGarbageChute"),
                    "heating_type": building.get("heatingType"),

                    # --- Геолокация и ЖК ---
                    "district": addr_map.get("raion"),
                    "street": addr_map.get("street"),
                    "house_number": addr_map.get("house"),
                    "lat": coords.get("lat"),
                    "lng": coords.get("lng"),
                    "jk_id": jk.get("id"),
                    "jk_name": jk.get("name"),
                    "developer_name": developer.get("name"),

                    # --- Условия сделки и финансы ---
                    "sale_type": bargain.get("saleType"),
                    "mortgage_allowed": bargain.get("mortgageAllowed"),

                    # !!! НОВЫЕ ПРИЗНАКИ: Финансовые условия !!!
                    "bargain_allowed": bargain.get("bargainAllowed"),
                    "is_subsidised_mortgage": offer.get("isSubsidisedMortgage"),
                    "from_developer": offer.get("fromDeveloper"),
                    "agent_fee": bargain.get("agentFee"),
                    "client_fee": bargain.get("clientFee"),

                    # --- Медиа и качество объявления ---
                    # !!! НОВЫЕ ПРИЗНАКИ: Медиа !!!
                    "has_video": "hasVideo" in photo_features,
                    "has_3d_tour": "has3dTour" in photo_features,
                    "photos_count": len(offer.get("photos") or []),
                    "is_premium": offer.get("isPremium"),
                    "is_top3": offer.get("isTop3"),

                    # --- Репутация продавца ---
                    # !!! НОВЫЕ ПРИЗНАКИ: Доверие к продавцу !!!
                    "account_type": user.get("accountType"),
                    "is_by_homeowner": offer.get("isByHomeowner"),
                    "user_trust_level": user.get("userTrustLevel"),
                    "is_super_agent": quality_info.get("isSuperAgent"),
                    "is_super_host": quality_info.get("isSuperHost"),
                    "personal_rating": user.get("personalRating"),

                    # --- Оценка рынка и время ---
                    # !!! НОВЫЕ ПРИЗНАКИ: Оценка Циан и возраст !!!
                    "good_price_label": good_price.get("priceLabel"),  # e.g., "Хорошая цена"
                    "price_estimation_range": good_price.get("estimationRange"),  # e.g., "3,8—4,6 млн ₽"
                    "added_timestamp": offer.get("addedTimestamp"),  # Для вычисления возраста объявления (days_since_added)

                    # --- Текст и таргет ---
                    "description": offer.get("description"),
                    "price_per_sqm": round(price / total_area, 2) if (price and total_area) else None,
                    "price": price,
                }

                # Пример безопасного извлечения цены для лога
                price = offer.get("bargainTerms", {}).get("price")
                print(f"Успешно: {cian_id} | Цена: {price}")

                dataset.append(ml_features)
        except Exception as e:
            print(e)
# После завершения всех циклов сохраняем результат
if dataset:
    df = DataFrame(dataset)
    # Убираем дубликаты на уровне Pandas на всякий случай (по колонке id)
    df = df.drop_duplicates(subset=["id"])
    df.to_csv("results.csv", index=False)
    print(f"Готово! Сохранено {len(df)} уникальных объявлений.")
else:
    print("Датасет пуст.")