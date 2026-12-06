"""Tests for seagrid.download.earthdata."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from seagrid.download import earthdata

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_granule(url):
    """Return a mock object with a data_links() method returning [url]."""
    g = MagicMock()
    g.data_links.return_value = [url]
    return g


# ---------------------------------------------------------------------------
# filename — pure function
# ---------------------------------------------------------------------------


class TestFilename:
    def test_monthly_par(self):
        assert (
            earthdata.filename(
                dtm="2010-01-01", timetype="mo", data_var="par", res="4km"
            )
            == "AQUA_MODIS.20100101_20100131.L3m.MO.PAR.par.4km.nc"
        )

    def test_monthly_chlor_a_9km(self):
        assert (
            earthdata.filename(
                dtm="2010-06-01", timetype="mo", data_var="chlor_a", res="9km"
            )
            == "AQUA_MODIS.20100601_20100630.L3m.MO.CHL.chlor_a.9km.nc"
        )

    def test_daily(self):
        assert (
            earthdata.filename(
                dtm="2010-03-15", timetype="DAY", data_var="par", res="4km"
            )
            == "AQUA_MODIS.20100315.L3m.DAY.PAR.par.4km.nc"
        )


# ---------------------------------------------------------------------------
# _temporal_range — pure function
# ---------------------------------------------------------------------------


class TestTemporalRange:
    def test_monthly_returns_full_month(self):
        t1, t2 = earthdata._temporal_range(pd.to_datetime("2010-01-15"), "mo")
        assert t1 == "2010-01-01"
        assert t2 == "2010-01-31"

    def test_monthly_february_non_leap(self):
        t1, t2 = earthdata._temporal_range(pd.to_datetime("2010-02-01"), "mo")
        assert t1 == "2010-02-01"
        assert t2 == "2010-02-28"

    def test_daily_returns_same_day(self):
        t1, t2 = earthdata._temporal_range(pd.to_datetime("2010-03-15"), "DAY")
        assert t1 == t2 == "2010-03-15"

    def test_8day_returns_correct_period(self):
        # day 10 falls in the 9–16 January period
        t1, t2 = earthdata._temporal_range(pd.to_datetime("2010-01-10"), "8D")
        assert t1 == "2010-01-09"
        assert t2 == "2010-01-16"


# ---------------------------------------------------------------------------
# download()
# ---------------------------------------------------------------------------


class TestDownload:
    @patch("seagrid.download.earthdata.earthaccess.login")
    def test_skips_if_file_already_exists(self, mock_login, tmp_path):
        fname = earthdata.filename(
            dtm="2010-01-01", timetype="mo", data_var="par", res="4km"
        )
        (tmp_path / fname).touch()
        with patch("seagrid.download.earthdata.earthaccess.search_data") as mock_search:
            earthdata.download(dtm="2010-01-01", datadir=tmp_path)
            mock_search.assert_not_called()

    @patch("seagrid.download.earthdata.earthaccess.login")
    def test_raises_for_unknown_data_var(self, mock_login, tmp_path):
        with pytest.raises(ValueError, match="No CMR short name"):
            earthdata.download(
                dtm="2010-01-01", data_var="unknown_var", datadir=tmp_path
            )

    @patch("seagrid.download.earthdata.earthaccess.login")
    @patch("seagrid.download.earthdata.earthaccess.search_data", return_value=[])
    def test_raises_when_no_granule_found(self, mock_search, mock_login, tmp_path):
        with pytest.raises(FileNotFoundError, match="No Earthdata granule found"):
            earthdata.download(dtm="2010-01-01", data_var="par", datadir=tmp_path)

    @patch("seagrid.download.earthdata.earthaccess.login")
    @patch("seagrid.download.earthdata.earthaccess.download")
    @patch("seagrid.download.earthdata.earthaccess.search_data")
    def test_passes_only_matching_granule(
        self, mock_search, mock_dl, mock_login, tmp_path
    ):
        fname = earthdata.filename(
            dtm="2010-01-01", timetype="mo", data_var="par", res="4km"
        )
        url = f"https://oceandata.sci.gsfc.nasa.gov/ob/getfile/{fname}"
        mock_search.return_value = [_mock_granule(url), _mock_granule("other_url")]

        earthdata.download(
            dtm="2010-01-01", data_var="par", timetype="mo", res="4km", datadir=tmp_path
        )

        passed_granules = mock_dl.call_args[0][0]
        assert len(passed_granules) == 1

    @patch("seagrid.download.earthdata.earthaccess.login")
    @patch("seagrid.download.earthdata.earthaccess.search_data", return_value=[])
    def test_search_uses_correct_short_name_for_par(
        self, mock_search, mock_login, tmp_path
    ):
        with pytest.raises(FileNotFoundError):
            earthdata.download(dtm="2010-01-01", data_var="par", datadir=tmp_path)
        assert mock_search.call_args[1]["short_name"] == "MODISA_L3m_PAR"

    @patch("seagrid.download.earthdata.earthaccess.login")
    @patch("seagrid.download.earthdata.earthaccess.search_data", return_value=[])
    def test_search_uses_correct_short_name_for_chlor_a(
        self, mock_search, mock_login, tmp_path
    ):
        with pytest.raises(FileNotFoundError):
            earthdata.download(dtm="2010-01-01", data_var="chlor_a", datadir=tmp_path)
        assert mock_search.call_args[1]["short_name"] == "MODISA_L3m_CHL"

    @patch("seagrid.download.earthdata.earthaccess.login")
    @patch("seagrid.download.earthdata.earthaccess.search_data", return_value=[])
    def test_search_temporal_range_for_monthly(self, mock_search, mock_login, tmp_path):
        with pytest.raises(FileNotFoundError):
            earthdata.download(
                dtm="2010-06-15", timetype="mo", data_var="par", datadir=tmp_path
            )
        assert mock_search.call_args[1]["temporal"] == ("2010-06-01", "2010-06-30")


# ---------------------------------------------------------------------------
# retrieve_file()
# ---------------------------------------------------------------------------


class TestRetrieveFile:
    @patch("seagrid.download.earthdata.earthaccess.login")
    @patch("seagrid.download.earthdata.earthaccess.get_requests_https_session")
    def test_writes_response_chunks_to_file(
        self, mock_get_session, mock_login, tmp_path
    ):
        fname = "AQUA_MODIS.20100101_20100131.L3m.MO.PAR.par.4km.nc"
        mock_resp = MagicMock()
        mock_resp.iter_content.return_value = [b"chunk1", b"chunk2"]
        mock_resp.raise_for_status.return_value = None
        mock_get_session.return_value.get.return_value = mock_resp

        earthdata.retrieve_file(fname, datadir=tmp_path)

        assert (tmp_path / fname).read_bytes() == b"chunk1chunk2"

    @patch("seagrid.download.earthdata.earthaccess.login")
    @patch("seagrid.download.earthdata.earthaccess.get_requests_https_session")
    def test_uses_correct_gsfc_url(self, mock_get_session, mock_login, tmp_path):
        fname = "AQUA_MODIS.20100101_20100131.L3m.MO.PAR.par.4km.nc"
        mock_resp = MagicMock()
        mock_resp.iter_content.return_value = []
        mock_resp.raise_for_status.return_value = None
        mock_get_session.return_value.get.return_value = mock_resp

        earthdata.retrieve_file(fname, datadir=tmp_path)

        url = mock_get_session.return_value.get.call_args[0][0]
        assert url == f"https://oceandata.sci.gsfc.nasa.gov/getfile/{fname}"


# ---------------------------------------------------------------------------
# download_granule()
# ---------------------------------------------------------------------------


class TestDownloadGranule:
    @patch("seagrid.download.earthdata.earthaccess.login")
    def test_skips_existing_file_by_default(self, mock_login, tmp_path):
        url = "https://example.com/AQUA_MODIS.20100101.nc"
        (tmp_path / "AQUA_MODIS.20100101.nc").touch()
        with patch(
            "seagrid.download.earthdata.earthaccess.get_requests_https_session"
        ) as mock_sess:
            earthdata.download_granule(url, datadir=tmp_path, replace=False)
            mock_sess.assert_not_called()

    @patch("seagrid.download.earthdata.earthaccess.login")
    @patch("seagrid.download.earthdata.earthaccess.get_requests_https_session")
    def test_replace_overwrites_existing_file(
        self, mock_get_session, mock_login, tmp_path
    ):
        url = "https://example.com/AQUA_MODIS.20100101.nc"
        (tmp_path / "AQUA_MODIS.20100101.nc").write_bytes(b"old")
        mock_resp = MagicMock()
        mock_resp.iter_content.return_value = [b"new"]
        mock_resp.raise_for_status.return_value = None
        mock_get_session.return_value.get.return_value = mock_resp

        earthdata.download_granule(url, datadir=tmp_path, replace=True)

        assert (tmp_path / "AQUA_MODIS.20100101.nc").read_bytes() == b"new"


# ---------------------------------------------------------------------------
# get_granules_list()
# ---------------------------------------------------------------------------


class TestGetGranulesList:
    @patch("seagrid.download.earthdata.earthaccess.login")
    @patch("seagrid.download.earthdata.earthaccess.search_data")
    def test_returns_urls(self, mock_search, mock_login):
        urls = ["https://example.com/file1.nc", "https://example.com/file2.nc"]
        mock_search.return_value = [_mock_granule(u) for u in urls]
        assert earthdata.get_granules_list(fileurl=True) == urls

    @patch("seagrid.download.earthdata.earthaccess.login")
    @patch("seagrid.download.earthdata.earthaccess.search_data")
    def test_returns_basenames_when_fileurl_false(self, mock_search, mock_login):
        urls = ["https://example.com/file1.nc", "https://example.com/file2.nc"]
        mock_search.return_value = [_mock_granule(u) for u in urls]
        assert earthdata.get_granules_list(fileurl=False) == ["file1.nc", "file2.nc"]

    @patch("seagrid.download.earthdata.earthaccess.login")
    @patch("seagrid.download.earthdata.earthaccess.search_data", return_value=[])
    def test_passes_bounding_box(self, mock_search, mock_login):
        earthdata.get_granules_list(lat1=-10, lat2=10, lon1=-20, lon2=20)
        assert mock_search.call_args[1]["bounding_box"] == (-20, -10, 20, 10)

    @patch("seagrid.download.earthdata.earthaccess.login")
    @patch("seagrid.download.earthdata.earthaccess.search_data", return_value=[])
    def test_passes_temporal_range(self, mock_search, mock_login):
        earthdata.get_granules_list(dtm1="2020-01-01", dtm2="2020-12-31")
        assert mock_search.call_args[1]["temporal"] == ("2020-01-01", "2020-12-31")

    @patch("seagrid.download.earthdata.earthaccess.login")
    @patch("seagrid.download.earthdata.earthaccess.search_data", return_value=[])
    def test_returns_empty_list_when_no_results(self, mock_search, mock_login):
        assert earthdata.get_granules_list() == []


# ---------------------------------------------------------------------------
# 2.5 interface: session(), fetch(), search(), exists()
# ---------------------------------------------------------------------------


class TestNewInterface:
    @patch("seagrid.download.earthdata.earthaccess.login")
    def test_session_raises_when_not_authenticated(self, mock_login):
        from seagrid.download import AuthenticationError

        mock_login.return_value = MagicMock(authenticated=False)
        with pytest.raises(AuthenticationError, match="netrc"):
            earthdata.session()

    @patch("seagrid.download.earthdata.earthaccess.login")
    @patch("seagrid.download.earthdata.earthaccess.get_requests_https_session")
    def test_fetch_uses_authenticated_session(self, mock_sess, mock_login, tmp_path):
        mock_resp = MagicMock()
        mock_resp.iter_content.return_value = [b"abc"]
        mock_sess.return_value.get.return_value = mock_resp
        out = earthdata.fetch("https://example.com/x.nc", tmp_path / "x.nc")
        assert out.read_bytes() == b"abc"
        mock_sess.return_value.get.assert_called_once()

    @patch("seagrid.download.earthdata.earthaccess.login")
    def test_fetch_skips_existing_without_login(self, mock_login, tmp_path):
        (tmp_path / "x.nc").write_bytes(b"old")
        earthdata.fetch("https://example.com/x.nc", tmp_path / "x.nc")
        mock_login.assert_not_called()

    @patch("seagrid.download.earthdata.earthaccess.login")
    @patch("seagrid.download.earthdata.earthaccess.search_data")
    def test_search_and_exists(self, mock_search, mock_login):
        mock_search.return_value = [_mock_granule("https://x/AQUA_MODIS.20100101.nc")]
        granules = earthdata.search(
            "MODISA_L3m_CHL", "2010-01-01", bbox=(-10, -5, 10, 5)
        )
        assert len(granules) == 1
        kw = mock_search.call_args.kwargs
        assert kw["temporal"] == ("2010-01-01T00:00:00", "2010-01-01T23:59:59")
        assert kw["bounding_box"] == (-10, -5, 10, 5)
        assert earthdata.exists(
            "MODISA_L3m_CHL", "AQUA_MODIS.20100101.nc", "2010-01-01"
        )
        assert not earthdata.exists(
            "MODISA_L3m_CHL", "AQUA_MODIS.20100102.nc", "2010-01-02"
        )
        # Searched by name: busy collections list too many granules per month.
        assert (
            mock_search.call_args.kwargs["granule_name"] == "*AQUA_MODIS.20100102.nc*"
        )
